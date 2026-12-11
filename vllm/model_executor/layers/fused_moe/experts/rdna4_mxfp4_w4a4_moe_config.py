# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch geometry for RDNA4 W4A4 MoE prefill."""

from dataclasses import dataclass, replace
from functools import lru_cache

MX_BLOCK_K = 32
WAVE_SIZE = 32
WAVE_COLUMNS = 64
FP8_WMMA_K = 16
LDS_K16_FRAGMENT_HALF_ROWS = 17
LDS_K16_FRAGMENT_WORDS = 2 * LDS_K16_FRAGMENT_HALF_ROWS * 2
K_CHUNK = 128
HALF_K_CHUNK = K_CHUNK // 2
MAX_WEIGHT_EXPONENT_SPAN = 11


def prefill_slot_token_limit(hidden: int, top_k: int) -> int:
    """Bound the BF16 routed-slot workspace by its signed byte offsets."""
    return ((1 << 31) - 1) // (2 * hidden * top_k)


@dataclass(frozen=True)
class GemmPipeline:
    prefetch_next_chunk: bool = True
    unroll_k32: bool = True
    lds_buffers: int = 1
    skip_terminal_stage: bool = False
    chunk_major_scales: bool = False
    weight_path: str = "lds"
    transpose_output: bool = False
    silu_lookup: bool = False
    bf8_weight_chunks: bool = False
    whole_k_chain: bool = False
    normalized_bf8_blocks: bool = False
    chain_panel_group: int = 0
    expanded_register_k32_group: int = 0
    merge_register_row_tiles: bool = False
    gate_hybrid_prefetch: int | None = None
    gate_hybrid_row_panels: int = 1
    gate_adaptive_row_panels: int = 0
    cooperative_short_gate_weights: bool = False
    scale_only_exact_down: bool = False
    refine_down_activation_norm: bool = False
    cooperative_down_weight_columns: int = 0

    def __post_init__(self):
        if self.lds_buffers not in (1, 2):
            raise ValueError("prefill supports one or two LDS buffers")
        packed_bf8 = self.weight_path in ("lds", "registers")
        decoded_bf8 = self.normalized_bf8_blocks and self.weight_path in (
            "decoded_lds",
            "expanded_registers",
        )
        if self.bf8_weight_chunks and (
            self.chunk_major_scales or not (packed_bf8 or decoded_bf8)
        ):
            raise ValueError("mixed BF8 requires checkpoint-ordered packed operands")
        if self.whole_k_chain and (not self.transpose_output or self.bf8_weight_chunks):
            raise ValueError("whole-K chains require folded row-wise accumulators")
        if self.normalized_bf8_blocks and (
            not self.transpose_output
            or self.whole_k_chain
            or not (packed_bf8 or decoded_bf8)
        ):
            raise ValueError("normalized BF8 blocks require row-wise packed gate/up")
        if self.chain_panel_group not in (0, 1, 2):
            raise ValueError("chained WMMA supports groups of one or two column panels")
        if self.expanded_register_k32_group not in (0, 1, 2, 4) or (
            self.expanded_register_k32_group
            and (not self.whole_k_chain or self.weight_path != "expanded_registers")
        ):
            raise ValueError("the register pipeline requires an expanded whole-K gate")
        if self.merge_register_row_tiles and not self.expanded_register_k32_group:
            raise ValueError("merged row tiles require the direct register pipeline")
        if self.gate_hybrid_prefetch is not None and (
            self.gate_hybrid_prefetch not in (0, 1, 2, 3)
            or not self.whole_k_chain
            or self.weight_path != "decoded_lds"
        ):
            raise ValueError(
                "hybrid staging requires the exact gate with decoded weights"
            )
        if self.gate_hybrid_row_panels not in (1, 2, 4) or (
            self.gate_hybrid_row_panels > 1 and self.gate_hybrid_prefetch is None
        ):
            raise ValueError("merged row panels require the K16 gate pipeline")
        if self.gate_adaptive_row_panels not in (0, 1, 2) or (
            self.gate_adaptive_row_panels and self.gate_hybrid_row_panels != 4
        ):
            raise ValueError("adaptive row panels require the four-panel merged gate")
        if self.cooperative_short_gate_weights and (
            not self.whole_k_chain
            or self.weight_path != "decoded_lds"
            or self.gate_hybrid_prefetch is not None
        ):
            raise ValueError(
                "cooperative short gate loading requires decoded LDS weights"
            )
        if self.scale_only_exact_down and (
            not self.transpose_output or self.guarded_gate
        ):
            raise ValueError("whole-K down requires transposed operands")
        if self.refine_down_activation_norm and not self.scale_only_exact_down:
            raise ValueError("activation norm refinement requires the exact down path")
        if self.cooperative_down_weight_columns and (
            self.cooperative_down_weight_columns not in (8, 16)
            or not self.scale_only_exact_down
            or self.weight_path != "decoded_lds"
        ):
            raise ValueError("cooperative down loading requires decoded exact down")
        if self.weight_path not in (
            "lds",
            "decoded_lds",
            "registers",
            "paired_registers",
            "expanded_registers",
        ):
            raise ValueError("unsupported weight operand path")

    @property
    def guarded_gate(self) -> bool:
        return self.whole_k_chain or self.normalized_bf8_blocks


@dataclass(frozen=True)
class PrefillConfig:
    """Gate/up and down geometry, operand staging and reduction."""

    waves: int = 4
    quant_threads: int = 256
    gate_up_rotation: int = 7
    max_gate_up_tiles: int = 1
    gate_up_row_tiles: int = 1
    max_down_groups: int = 4
    down_group_tiles: int = 0
    odd_down_groups: bool = False
    down_waves: int | None = None  # Inherit the gate/up wave count by default.
    down_wave_columns: int = 64
    down_tail_wave_columns: int | None = None
    down_row_tiles: int = 1
    widen_exact_down: bool = False
    chain_gate_up: bool = True
    lds_layout: str = "padded"
    gate_up_pipeline: GemmPipeline = GemmPipeline()
    down_pipeline: GemmPipeline = GemmPipeline()
    reuse_down_activations: bool = False
    fuse_down_reduce: bool = True
    wave_down_reduce: bool = False
    group_major_down_slots: bool = False
    pack_down_slots: bool = False
    down_reduction_stripes: int = 1
    gate_activation_lut: bool = False
    preexpand_gate_activations: bool = False
    gate_weight_cache_experts: int = 0
    prioritize_down_slot_stores: bool = False

    def __post_init__(self):
        if self.gate_weight_cache_experts < 0 or (
            (self.gate_weight_cache_experts > 0)
            != (self.gate_up_pipeline.weight_path == "expanded_registers")
        ):
            raise ValueError("expanded gate registers require an expert-sized cache")
        if self.waves not in (2, 4):
            raise ValueError("prefill supports two or four wave32s per workgroup")
        if self.quant_threads not in (128, 256):
            raise ValueError("quantization supports 128 or 256 threads per workgroup")
        if self.gate_up_rotation < 0:
            raise ValueError("gate/up K rotation must be nonnegative")
        if self.max_gate_up_tiles not in (1, 2, 4):
            raise ValueError("maximum gate/up tiles per workgroup must be 1, 2, or 4")
        hybrid = self.gate_up_pipeline.gate_hybrid_prefetch is not None
        wave_limit = 16 if hybrid and self.gate_up_pipeline.lds_buffers == 1 else 8
        if (
            self.gate_up_row_tiles not in (1, 2, 4, 8)
            or self.threads > wave_limit * WAVE_SIZE
        ):
            raise ValueError("gate/up row tiles exceed the staging wave limit")
        if self.gate_up_row_tiles % self.gate_up_pipeline.gate_hybrid_row_panels:
            raise ValueError("row panels must divide the routed gate tile")
        if (
            self.gate_up_pipeline.merge_register_row_tiles
            and self.gate_up_row_tiles == 1
        ):
            raise ValueError("merged row tiles require more than one routed row tile")
        if self.down_pipeline.merge_register_row_tiles:
            raise ValueError("merged row tiles are a gate/up schedule")
        if self.down_pipeline.gate_hybrid_prefetch is not None:
            raise ValueError("hybrid K16 staging is a gate/up schedule")
        if (
            self.gate_up_pipeline.gate_adaptive_row_panels
            and self.gate_up_row_tiles != 8
        ):
            raise ValueError("adaptive row panels require a 128-row gate tile")
        if self.down_pipeline.cooperative_short_gate_weights:
            raise ValueError("cooperative short weight loading is a gate/up schedule")
        if self.gate_up_pipeline.scale_only_exact_down:
            raise ValueError("cached down scales are a down projection schedule")
        if self.max_down_groups not in (1, 2, 4, 8, 9):
            raise ValueError("unsupported maximum down column groups")
        if not 0 <= self.down_group_tiles <= 8:
            raise ValueError("down column groups support up to eight tiles")
        if self.down_waves not in (None, 2, 4):
            raise ValueError("down supports two or four wave32s per workgroup")
        if (
            self.down_row_tiles not in (1, 2, 4)
            or self.down_threads > 8 * WAVE_SIZE
            or (4 * self.down_tile_n) % self.down_threads
        ):
            raise ValueError("down row tiles must preserve integral weight loading")
        if self.down_wave_columns not in (32, 64):
            raise ValueError("down projection supports 32 or 64 columns per wave")
        if self.down_tail_wave_columns is not None and (
            self.down_tail_wave_columns != 32
            or self.down_wave_columns != 64
            or not self.down_group_tiles
        ):
            raise ValueError("narrow down tails require explicit 64-column main waves")
        if self.widen_exact_down and (
            not self.down_pipeline.scale_only_exact_down
            or self.down_tile_m != 64
            or self.down_tile_n != 128
            or self.down_group_tiles != 4
            or not self.group_major_down_slots
            or self.pack_down_slots
        ):
            raise ValueError("wider exact down requires M64 N128 grouped fallback")
        if self.down_reduction_stripes not in (1, 2, 4):
            raise ValueError("down reduction supports groups of 1, 2 or 4 stripes")
        if self.lds_layout not in ("padded", "compact", "swizzled"):
            raise ValueError("LDS layout must be padded, compact, or swizzled")
        if (
            self.wave_down_reduce or self.group_major_down_slots or self.pack_down_slots
        ) and not self.fuse_down_reduce:
            raise ValueError(
                "wave reduction and alternate slot layouts require the fused epilogue"
            )

    @property
    def threads(self) -> int:
        return self.waves * self.gate_up_row_tiles * WAVE_SIZE

    @property
    def tile_m(self) -> int:
        # Four loaders per routed row, one for each 16-byte K32 block.
        return self.threads // (K_CHUNK // MX_BLOCK_K)

    @property
    def tile_n(self) -> int:
        return self.waves * WAVE_COLUMNS

    @property
    def down_threads(self) -> int:
        return (self.down_waves or self.waves) * self.down_row_tiles * WAVE_SIZE

    @property
    def down_tile_m(self) -> int:
        return self.down_threads // (K_CHUNK // MX_BLOCK_K)

    @property
    def down_tile_n(self) -> int:
        return (self.down_waves or self.waves) * self.down_wave_columns

    @property
    def down_tail_tile_n(self) -> int:
        return (self.down_waves or self.waves) * (
            self.down_tail_wave_columns or self.down_wave_columns
        )

    @property
    def route_block_size(self) -> int:
        """Align once and let either projection partition wider routed blocks."""
        return max(self.tile_m, self.down_tile_m)

    @property
    def weight_lds_pitch(self) -> int:
        """32-bit words per packed FP4 row in one LDS slot."""
        return K_CHUNK // 8 + (2 if self.lds_layout == "padded" else 0)

    @property
    def activation_lds_pitch(self) -> int:
        """32-bit words per expanded FP8 row in one LDS slot."""
        return K_CHUNK // 4 + (4 if self.lds_layout == "padded" else 0)

    def factor_lds_pitch(self, rows: int) -> int:
        """32-bit words between the scale factors for adjacent K32 blocks."""
        return rows + (8 if self.lds_layout == "swizzled" else 0)

    def weight_stage_pitch(self, pipeline: GemmPipeline) -> int:
        """32-bit words per weight row staged in LDS."""
        if pipeline.weight_path == "decoded_lds":
            return self.activation_lds_pitch
        if pipeline.weight_path == "lds":
            return self.weight_lds_pitch
        return 0

    def lds_bytes(self, hidden: int, intermediate: int) -> int:
        def activation_words(tile_m: int) -> int:
            factor_words = self.factor_lds_pitch(tile_m) * (K_CHUNK // MX_BLOCK_K)
            return tile_m * self.activation_lds_pitch + factor_words

        gate_up_words = self.gate_up_pipeline.lds_buffers * (
            self.tile_n * self.weight_stage_pitch(self.gate_up_pipeline)
            + activation_words(self.tile_m)
            + self.threads // WAVE_SIZE
        )
        if self.gate_up_pipeline.gate_hybrid_prefetch is not None:
            chunk = HALF_K_CHUNK if hidden % K_CHUNK else K_CHUNK
            fragment_words = (
                self.gate_up_pipeline.lds_buffers
                * (self.tile_n // 16)
                * (chunk // FP8_WMMA_K)
                * LDS_K16_FRAGMENT_WORDS
            )
            gate_up_words = max(gate_up_words, fragment_words + self.tile_m + 3)
        down_buffers = self.down_pipeline.lds_buffers
        down_activation_slots = (
            intermediate // K_CHUNK
            if self.down_activations_resident(hidden, intermediate)
            else down_buffers
        )
        down_words = (
            down_buffers
            * (
                self.down_tile_n * self.weight_stage_pitch(self.down_pipeline)
                + self.down_threads // WAVE_SIZE
            )
            + down_activation_slots * activation_words(self.down_tile_m)
            + self.down_tile_m
            + (
                (self.down_tile_m + WAVE_SIZE - 1) // WAVE_SIZE
                if self.wave_down_reduce
                else 0
            )
        )
        allocation = 4 * max(gate_up_words, down_words)
        if self.widen_exact_down:
            return max(
                allocation,
                exact_down_config(self, hidden).lds_bytes(hidden, intermediate),
            )
        return allocation

    def supports_shape(self, hidden: int, intermediate: int) -> bool:
        return (
            hidden > 0
            and intermediate > 0
            and hidden % self.down_tail_tile_n == 0
            and self.down_group_tiles <= hidden // self.down_tile_n
            and (2 * intermediate) % self.tile_n == 0
            and hidden % HALF_K_CHUNK == 0
            and intermediate % HALF_K_CHUNK == 0
            and (
                not self.down_pipeline.cooperative_down_weight_columns
                or (
                    intermediate % K_CHUNK == HALF_K_CHUNK
                    and (self.down_tile_n * 2) % self.down_threads == 0
                )
            )
        )

    @staticmethod
    def _column_tile_divisor(tiles: int, limit: int) -> int:
        return next(
            groups for groups in (8, 4, 2, 1) if groups <= limit and tiles % groups == 0
        )

    def gate_up_tiles(self, columns: int) -> int:
        return self._column_tile_divisor(columns // self.tile_n, self.max_gate_up_tiles)

    def down_groups(self, columns: int) -> int:
        if self.down_group_tiles:
            group_columns = self.down_group_tiles * self.down_tile_n
            return (columns + group_columns - 1) // group_columns
        tiles = columns // self.down_tile_n
        if self.odd_down_groups:
            return next(
                groups
                for groups in range(self.max_down_groups, 0, -1)
                if tiles % groups == 0
            )
        return self._column_tile_divisor(tiles, self.max_down_groups)

    def down_tail_tiles(self, columns: int) -> int:
        if self.down_group_tiles:
            group_columns = self.down_group_tiles * self.down_tile_n
            return (columns % group_columns) // self.down_tail_tile_n
        return 0

    def down_activations_resident(self, hidden: int, intermediate: int) -> bool:
        return (
            self.reuse_down_activations
            and intermediate in (K_CHUNK, 2 * K_CHUNK)
            and hidden // self.down_tile_n > self.down_groups(hidden)
        )


DEFAULT_PREFILL_CONFIG = PrefillConfig()


@lru_cache(maxsize=128)
def exact_down_config(config: PrefillConfig, hidden: int) -> PrefillConfig:
    """Use two wider exact tiles in the same 512-column reduction group."""
    return replace(
        config,
        widen_exact_down=False,
        down_waves=4,
        down_wave_columns=64,
        down_tail_wave_columns=32 if hidden % 512 else None,
        down_row_tiles=2,
        down_group_tiles=2,
    )


SWIZZLED_PREFILL_CONFIG = PrefillConfig(lds_layout="swizzled")
TWO_WAVE_PREFILL_CONFIG = replace(SWIZZLED_PREFILL_CONFIG, waves=2)
NARROW_DOWN_PREFILL_CONFIG = replace(SWIZZLED_PREFILL_CONFIG, down_wave_columns=32)
TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG = replace(NARROW_DOWN_PREFILL_CONFIG, waves=2)
K32_LOOP = GemmPipeline(unroll_k32=False)
K32_LOOP_PREFILL_CONFIG = replace(
    SWIZZLED_PREFILL_CONFIG, gate_up_pipeline=K32_LOOP, down_pipeline=K32_LOOP
)

# (experts, hidden, intermediate, top_k) for the audited dense gate/up tiles.
DECODED_GATE_ROW_TILES = {
    (128, 1536, 128, 4): 4,
    (64, 2304, 384, 6): 2,
    (64, 4096, 512, 8): 2,
    (32, 1024, 2048, 2): 2,
}

# (experts, hidden, intermediate, top_k) for the audited WMMA orientations.
TRANSPOSED_PROJECTIONS = {
    (256, 2048, 512, 8): ("down",),
    (256, 2048, 256, 8): ("gate_up", "down"),
    (256, 2048, 128, 8): ("gate_up",),
    (64, 2304, 384, 6): ("gate_up", "down"),
    (64, 4096, 512, 8): ("gate_up", "down"),
    (128, 1536, 128, 4): ("gate_up", "down"),
    (32, 1024, 2048, 2): ("gate_up", "down"),
    (32, 1920, 384, 4): ("gate_up", "down"),
}
MIXED_BF8_GATE_SHAPE = (64, 3072, 640, 6)
SILU_LOOKUP_SHAPES = {(32, 1024, 2048, 2), MIXED_BF8_GATE_SHAPE}
EXPANDED_GATE_MIN_ROWS = {
    (32, 1920, 384, 4): 6144,
    (32, 1024, 2048, 2): 10240,
    (64, 4096, 512, 8): 10240,
}
GUARDED_GATE_EXPANSION_MIN_ROWS = {
    (24, 1984, 320, 3): 4096,
    (64, 2304, 384, 6): 9216,
    (128, 1536, 128, 4): 12288,
}
WHOLE_K_GATE_SHAPES = {
    (256, 2048, 512, 8): 8192,
    (256, 2048, 128, 8): 16384,
    (64, 4096, 512, 8): 8192,
    (64, 2304, 384, 6): 8192,
}
WHOLE_K_EXPANDED_GATE_SHAPES = {
    (32, 1920, 384, 4),
    (32, 1024, 2048, 2),
    (64, 4096, 512, 8),
    *GUARDED_GATE_EXPANSION_MIN_ROWS,
}
MIN_WHOLE_K_NORM_LIMIT = 1 << 22
GUARDED_DOWN_SHAPES = {
    (80, 2816, 448, 6),
    (128, 3456, 704, 6),
    (224, 3328, 640, 7),
}
# Inclusive token window and down column tiles per reduction group.
SMALL_EXPERT_DOWN_SCHEDULES = {
    (32, 2688, 320, 3): (2048, 32768, 3),
    (48, 2560, 448, 4): (4096, 16384, 4),
    (56, 3072, 576, 5): (4096, 16384, 4),
}
CHECKPOINT_TP1_DOWN_SHAPE = (256, 2048, 512, 8)
CHECKPOINT_TP2_MERGED_GATE_SHAPE = (256, 2048, 256, 8)
LONG_PREFILL_GATE_SHAPES = {
    (72, 2304, 576, 4),
    (192, 3840, 896, 6),
    CHECKPOINT_TP1_DOWN_SHAPE,
    CHECKPOINT_TP2_MERGED_GATE_SHAPE,
}
LONG_PREFILL_WIDE_DOWN_SHAPES = {
    (192, 3840, 896, 6),
}


def supports_long_aligned_projection(shape: tuple[int, int, int, int]) -> bool:
    experts, hidden, intermediate, top_k = shape
    return (
        168 <= experts <= 224
        and 2816 <= hidden <= 3328
        and 512 <= intermediate <= 640
        and hidden % K_CHUNK == 0
        and intermediate % K_CHUNK == 0
        and 6 <= top_k <= 7
    )


def supports_high_top_k_odd_down(shape: tuple[int, int, int, int]) -> bool:
    experts, hidden, intermediate, top_k = shape
    return (
        128 <= experts <= 224
        and 2816 <= hidden <= 3584
        and 448 <= intermediate <= 704
        and hidden % K_CHUNK == 0
        and intermediate % K_CHUNK == HALF_K_CHUNK
        and 7 <= top_k <= 8
    )


def supports_guarded_down(
    shape: tuple[int, int, int, int], *, folded_gate: bool = True
) -> bool:
    """Return whether the routed geometry has a measured exact-down schedule."""
    if shape in GUARDED_DOWN_SHAPES:
        return True
    if (
        shape == CHECKPOINT_TP1_DOWN_SHAPE
        or shape in SMALL_EXPERT_DOWN_SCHEDULES
        or supports_guarded_short_down(shape)
        or supports_long_aligned_projection(shape)
        or supports_high_top_k_odd_down(shape)
        or supports_wide_merged_gate(shape)
    ):
        return folded_gate
    experts, hidden, intermediate, top_k = shape
    aligned_k = intermediate % K_CHUNK == 0
    if aligned_k:
        minimum_hidden = 2048
        valid_intermediate = 384 <= intermediate <= 640
    else:
        minimum_hidden = 2304
        valid_intermediate = (
            320 <= intermediate <= 704 and intermediate % K_CHUNK == HALF_K_CHUNK
        )
    return (
        folded_gate
        and 64 <= experts <= 192
        and minimum_hidden <= hidden <= 3584
        and hidden % 128 == 0
        and valid_intermediate
        and 4 <= top_k <= 6
    )


def supports_shared_decoded_gate(shape: tuple[int, int, int, int]) -> bool:
    """Return whether the geometry is in the measured decoded row-sharing range."""
    _, hidden, intermediate, _ = shape
    return (
        shape not in TRANSPOSED_PROJECTIONS
        and shape != MIXED_BF8_GATE_SHAPE
        and 1984 <= hidden <= 3584
        and 256 <= intermediate <= 768
    )


def supports_wide_merged_gate(shape: tuple[int, int, int, int]) -> bool:
    experts, hidden, intermediate, top_k = shape
    return (
        192 <= experts <= 320
        and 3840 <= hidden <= 4608
        and hidden % K_CHUNK == 0
        and 640 <= intermediate <= 896
        and intermediate % HALF_K_CHUNK == 0
        and 6 <= top_k <= 8
    )


def supports_guarded_short_gate(shape: tuple[int, int, int, int]) -> bool:
    """Return whether the measured short-K and two-wave geometry applies."""
    experts, hidden, intermediate, top_k = shape
    return (
        32 <= experts <= 96
        and hidden in (1984, 2112)
        and 320 <= intermediate <= 576
        and intermediate % K_CHUNK == HALF_K_CHUNK
        and top_k == 4
    )


def supports_guarded_short_down(shape: tuple[int, int, int, int]) -> bool:
    """Return whether the guarded short-K down schedule applies."""
    return shape == (24, 1984, 320, 3) or supports_guarded_short_gate(shape)


def prefill_geometry(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
) -> PrefillConfig:
    """Choose the shared row tile and K32 loop schedule."""
    if not DEFAULT_PREFILL_CONFIG.supports_shape(hidden, intermediate):
        if TWO_WAVE_PREFILL_CONFIG.supports_shape(hidden, intermediate):
            return TWO_WAVE_PREFILL_CONFIG
        if TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG.supports_shape(hidden, intermediate):
            return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
        raise ValueError(f"unsupported prefill shape: {hidden=}, {intermediate=}")

    # Narrow down panels reduce live accumulators for very short or long K.
    if intermediate == K_CHUNK:
        return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
    if not folded_weights:
        return K32_LOOP_PREFILL_CONFIG
    short_sparse_batch = rows <= 128 and rows * top_k <= experts * 8 and hidden <= 2304
    if intermediate >= hidden and intermediate >= 1024:
        if short_sparse_batch:
            return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
        return NARROW_DOWN_PREFILL_CONFIG
    if short_sparse_batch:
        return TWO_WAVE_PREFILL_CONFIG
    return SWIZZLED_PREFILL_CONFIG


@lru_cache(maxsize=256)
def pipeline_prefill_config(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
) -> PrefillConfig:
    """Choose the geometry and projection pipelines for gfx1201."""
    config = prefill_geometry(
        rows=rows,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=folded_weights,
    )
    if (
        config == SWIZZLED_PREFILL_CONFIG
        and (experts, hidden, intermediate, top_k) == (256, 2048, 256, 8)
        and rows <= 192
    ):
        config = TWO_WAVE_PREFILL_CONFIG
    gate = replace(config.gate_up_pipeline, skip_terminal_stage=True)
    down = replace(config.down_pipeline, skip_terminal_stage=True)
    short_k_reuse = (intermediate, config.waves) == (2 * K_CHUNK, 2) and rows <= 128
    if not folded_weights:
        if rows <= 128:
            return replace(config, gate_up_pipeline=gate)
        if rows < 4096:
            return replace(config, down_pipeline=down, wave_down_reduce=True)
    elif (intermediate == K_CHUNK and rows < 4096) or short_k_reuse:
        return replace(
            config,
            gate_up_pipeline=gate,
            down_pipeline=down,
            reuse_down_activations=True,
            wave_down_reduce=True,
        )
    elif intermediate >= hidden and intermediate >= 1024:
        return replace(config, down_pipeline=down, wave_down_reduce=True)
    elif intermediate > K_CHUNK and intermediate % (2 * K_CHUNK):
        return replace(config, wave_down_reduce=True)
    return replace(config, wave_down_reduce=True, group_major_down_slots=True)


@lru_cache(maxsize=256)
def recommended_prefill_config(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
    mixed_gate_weights: bool = False,
    silu_lookup_available: bool = False,
    whole_k_gate_available: bool = False,
    whole_k_down_available: bool = False,
    normalized_bf8_weights: bool = False,
) -> PrefillConfig:
    """Select the audited projection and slot schedules for gfx1201."""
    config = pipeline_prefill_config(
        rows=rows,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=folded_weights,
    )
    extra_groups = replace(
        config,
        max_down_groups=8 if hidden % K_CHUNK else config.max_down_groups,
        odd_down_groups=True,
    )
    if extra_groups.down_groups(hidden) > config.down_groups(hidden):
        config = extra_groups
    if rows <= 512 and (hidden, intermediate) == (2048, 6 * K_CHUNK):
        config = replace(config, down_wave_columns=32, max_down_groups=8)
    if rows <= 512 and can_pack_gate_scales(hidden, intermediate, experts):
        config = replace(
            config,
            gate_up_pipeline=replace(config.gate_up_pipeline, chunk_major_scales=True),
        )
    shape = (experts, hidden, intermediate, top_k)
    narrow_down = supports_guarded_short_down(shape)
    long_dense_expert_shape = (
        128 <= experts <= 224
        and 3072 <= hidden <= 3328
        and hidden % K_CHUNK == 0
        and intermediate in (576, 640)
        and 6 <= top_k <= 7
    )
    if narrow_down:
        tuned_prefill_max_rows = prefill_slot_token_limit(hidden, top_k)
    elif long_dense_expert_shape or shape in LONG_PREFILL_GATE_SHAPES:
        tuned_prefill_max_rows = 65535
    else:
        tuned_prefill_max_rows = 32768
    expanded_gate_max_rows = tuned_prefill_max_rows if narrow_down else 16384
    short_guard = whole_k_gate_available and supports_guarded_short_gate(shape)
    short_register_gate = (
        short_guard
        and 4096 <= rows <= expanded_gate_max_rows
        and rows * top_k >= experts * 320
    )
    if not folded_weights:
        if (
            mixed_gate_weights
            and shape == MIXED_BF8_GATE_SHAPE
            and 4096 <= rows <= 8192
        ):
            config = replace(
                config,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline,
                    bf8_weight_chunks=True,
                    normalized_bf8_blocks=normalized_bf8_weights,
                    transpose_output=True,
                    silu_lookup=silu_lookup_available,
                ),
            )
        elif (
            normalized_bf8_weights
            and shape == MIXED_BF8_GATE_SHAPE
            and 8192 < rows <= 16384
        ):
            config = replace(
                config,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline,
                    normalized_bf8_blocks=True,
                    transpose_output=True,
                ),
            )
        if config.gate_up_pipeline.normalized_bf8_blocks:
            if rows <= 8192:
                return replace(
                    config,
                    gate_up_row_tiles=2,
                    gate_up_pipeline=replace(
                        config.gate_up_pipeline, weight_path="decoded_lds"
                    ),
                )
            config = replace(
                config,
                gate_weight_cache_experts=experts,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline,
                    weight_path="expanded_registers",
                    lds_buffers=2,
                    skip_terminal_stage=True,
                ),
            )
        return config
    if rows <= 768 and (experts, hidden, intermediate, top_k) == (32, 1920, 384, 4):
        config = replace(config, down_reduction_stripes=4)
    dense = rows >= 2048 and rows * top_k >= experts * 16
    if (experts, hidden, top_k) == (256, 2048, 8):
        if intermediate == K_CHUNK and 2048 <= rows <= 16384:
            config = replace(
                config,
                gate_up_row_tiles=4 if rows >= 4096 else 2,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline, weight_path="decoded_lds"
                ),
            )
            if rows <= 8192:
                config = replace(config, down_waves=4)
        if intermediate == 2 * K_CHUNK and 4096 <= rows <= 8192:
            config = replace(
                config,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline, weight_path="paired_registers"
                ),
            )
        if intermediate == K_CHUNK and rows >= 4096:
            down = replace(config.down_pipeline, skip_terminal_stage=True)
            config = replace(config, down_pipeline=down)
        elif intermediate == 2 * K_CHUNK and dense and rows <= 6144:
            down = replace(
                config.down_pipeline, unroll_k32=False, skip_terminal_stage=True
            )
            config = replace(config, down_pipeline=down)
    if 4096 <= rows <= 8192:
        row_tiles = DECODED_GATE_ROW_TILES.get(shape)
        if row_tiles is not None:
            config = replace(
                config,
                gate_up_row_tiles=row_tiles,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline, weight_path="decoded_lds"
                ),
            )
        elif shape == (32, 1920, 384, 4):
            config = replace(
                config,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline, weight_path="registers"
                ),
            )
        if shape == (64, 2304, 384, 6):
            config = replace(
                config,
                down_pipeline=replace(config.down_pipeline, weight_path="registers"),
            )
    if (
        rows >= 4096
        and rows * top_k >= experts * 128
        and supports_shared_decoded_gate(shape)
        and not (whole_k_gate_available and shape in GUARDED_GATE_EXPANSION_MIN_ROWS)
    ):
        whole_k = whole_k_gate_available and (hidden % K_CHUNK == 0 or short_guard)
        shared_k16 = (
            whole_k
            and hidden % K_CHUNK == 0
            and config.waves == 2
            and 32 <= experts <= 128
            and 320 <= intermediate <= 704
            and intermediate % K_CHUNK == HALF_K_CHUNK
            and 6144 <= rows <= tuned_prefill_max_rows
            and rows * top_k >= experts * 256
        )
        if shared_k16 or rows <= (16384 if whole_k else 8192):
            # Two row tiles reuse each decoded weight tile in a dense expert batch.
            config = replace(
                config,
                gate_up_row_tiles=2,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline,
                    weight_path="decoded_lds",
                    transpose_output=True,
                    whole_k_chain=whole_k,
                    cooperative_short_gate_weights=short_guard
                    and not short_register_gate,
                ),
            )
            if shared_k16:
                # Dense routed tiles reuse a decoded K16 weight fragment.
                merge_panels = 8192 <= rows <= 16384 and rows * top_k >= experts * 384
                config = replace(
                    config,
                    gate_up_row_tiles=8 if merge_panels else 4,
                    gate_up_pipeline=replace(
                        config.gate_up_pipeline,
                        gate_hybrid_prefetch=0,
                        gate_hybrid_row_panels=4 if merge_panels else 1,
                        lds_buffers=1,
                    ),
                )
    if dense and (hidden, intermediate) == (2048, 512):
        gate = replace(config.gate_up_pipeline, unroll_k32=False)
        config = replace(config, gate_up_pipeline=gate)
    if dense and (hidden, intermediate) in (
        (2048, 128),
        (2048, 256),
        (2304, 384),
        (1024, 2048),
    ):
        gate = replace(
            config.gate_up_pipeline,
            prefetch_next_chunk=intermediate == K_CHUNK,
            chain_panel_group=2 if config.waves == 4 else 0,
        )
        config = replace(config, gate_up_pipeline=gate, preexpand_gate_activations=True)
    if intermediate == K_CHUNK and rows >= 512:
        config = replace(
            config,
            gate_activation_lut=True,
            pack_down_slots=True,
            max_down_groups=8
            if (hidden, top_k) == (2048, 8)
            else config.max_down_groups,
        )
    elif rows >= 2048:
        pack = (
            (hidden, intermediate) == (2048, 2 * K_CHUNK)
            or (intermediate == 3 * K_CHUNK and config.waves == 4)
            or (intermediate >= hidden and intermediate >= 1024)
        )
        config = replace(config, gate_activation_lut=True, pack_down_slots=pack)
    if 4096 <= rows <= 8192:
        projections = TRANSPOSED_PROJECTIONS.get(shape, ())
        if "gate_up" in projections:
            config = replace(
                config,
                gate_up_pipeline=replace(
                    config.gate_up_pipeline, transpose_output=True
                ),
            )
        if "down" in projections:
            config = replace(
                config,
                down_pipeline=replace(config.down_pipeline, transpose_output=True),
                group_major_down_slots=True,
                pack_down_slots=False,
            )
        if silu_lookup_available and shape in SILU_LOOKUP_SHAPES:
            config = replace(
                config,
                gate_up_pipeline=replace(config.gate_up_pipeline, silu_lookup=True),
            )
    if shape == (256, 2048, K_CHUNK, 8) and 6144 <= rows <= 12288:
        config = replace(config, prioritize_down_slot_stores=True)
        if rows <= 8192:
            config = replace(
                config,
                group_major_down_slots=True,
                pack_down_slots=False,
                down_waves=4,
                down_wave_columns=64,
                down_pipeline=replace(
                    config.down_pipeline,
                    transpose_output=True,
                    skip_terminal_stage=True,
                    unroll_k32=False,
                ),
            )
    if whole_k_gate_available and 4096 <= rows <= WHOLE_K_GATE_SHAPES.get(shape, 0):
        config = replace(
            config,
            gate_up_pipeline=replace(
                config.gate_up_pipeline,
                transpose_output=True,
                whole_k_chain=True,
            ),
        )
    expanded_min_rows = EXPANDED_GATE_MIN_ROWS.get(shape)
    if whole_k_gate_available:
        expanded_min_rows = GUARDED_GATE_EXPANSION_MIN_ROWS.get(
            shape, expanded_min_rows
        )
    if short_register_gate:
        expanded_min_rows = 4096
    if (
        expanded_min_rows is not None
        and expanded_min_rows <= rows <= expanded_gate_max_rows
    ):
        whole_k_chain = short_register_gate or (
            whole_k_gate_available and shape in WHOLE_K_EXPANDED_GATE_SHAPES
        )
        if (
            whole_k_chain
            and config.waves == 2
            and 2 * intermediate % (4 * WAVE_COLUMNS) == 0
        ):
            # Two row panels share each loaded weight fragment within a wave.
            config = replace(config, waves=4, down_waves=config.down_waves or 2)
        # A short K stage uses a single K32 group on the measured two-wave geometry.
        register_k32_group = 1 if hidden % K_CHUNK else 4
        merge_row_tiles = short_register_gate or (
            whole_k_chain and shape == (24, 1984, 320, 3)
        )
        row_tiles = config.gate_up_row_tiles
        prefetch = config.gate_up_pipeline.prefetch_next_chunk
        if merge_row_tiles:
            # Increase reuse once there are enough routed rows for four tiles.
            register_k32_group = 2
            four_tile_min_rows = 8192 if short_register_gate else 8193
            row_tiles = 4 if rows >= four_tile_min_rows else 2
            prefetch = row_tiles == 2
        config = replace(
            config,
            gate_up_row_tiles=row_tiles,
            gate_weight_cache_experts=experts,
            gate_up_pipeline=replace(
                config.gate_up_pipeline,
                weight_path="expanded_registers",
                transpose_output=True,
                whole_k_chain=whole_k_chain,
                expanded_register_k32_group=register_k32_group if whole_k_chain else 0,
                merge_register_row_tiles=merge_row_tiles,
                prefetch_next_chunk=prefetch,
            ),
        )
    if (
        whole_k_gate_available
        and 8192 <= rows <= 16384
        and shape in {(256, 2048, 128, 8), (256, 2048, 512, 8)}
    ):
        use_k16_fragments = intermediate == 128
        config = replace(
            config,
            gate_up_row_tiles=4 if use_k16_fragments else 2,
            gate_weight_cache_experts=0,
            gate_up_pipeline=replace(
                config.gate_up_pipeline,
                whole_k_chain=True,
                weight_path="decoded_lds",
                transpose_output=True,
                expanded_register_k32_group=0,
                lds_buffers=1,
                gate_hybrid_prefetch=0 if use_k16_fragments else None,
            ),
        )
    high_top_k_odd_down = supports_high_top_k_odd_down(shape)
    checkpoint_tp1_down = shape == CHECKPOINT_TP1_DOWN_SHAPE
    short_down_k = intermediate % K_CHUNK == HALF_K_CHUNK
    routed_rows = rows * top_k
    aligned_down = intermediate % K_CHUNK == 0 and shape not in GUARDED_DOWN_SHAPES
    aligned_projection_shape = supports_long_aligned_projection(shape)
    extended_aligned = (
        aligned_projection_shape
        and 16384 < rows <= 32768
        and routed_rows >= experts * 512
    )
    aligned_shared_gate_shape = (
        48 <= experts <= 224
        and 2560 <= hidden <= 3584
        and 384 <= intermediate <= 704
        and hidden % K_CHUNK == 0
        and intermediate % HALF_K_CHUNK == 0
        and 4 <= top_k <= 8
        and supports_shared_decoded_gate(shape)
    )
    # Four column waves already reuse the operands at low routed density.
    early_gate_min_routes_per_expert = 256 if config.waves == 2 else 512
    early_shared_gate = (
        aligned_shared_gate_shape
        and 8192 <= rows <= 16384
        and routed_rows >= experts * early_gate_min_routes_per_expert
        and config.gate_up_pipeline.gate_hybrid_prefetch is None
    )
    long_shared_gate = (
        aligned_shared_gate_shape
        and 16384 < rows <= tuned_prefill_max_rows
        and routed_rows >= experts * 512
    )
    long_only_down = (
        aligned_down and not checkpoint_tp1_down and (experts > 192 or top_k > 6)
    )
    early_aligned_down = (
        long_only_down
        and aligned_projection_shape
        and 4096 <= rows <= 16384
        and routed_rows >= experts * 256
    )
    dense_aligned_down = (
        extended_aligned or (aligned_down and long_shared_gate) or early_aligned_down
    )
    down_min_rows, down_max_rows = (
        (8192, tuned_prefill_max_rows)
        if checkpoint_tp1_down
        else (8192, 16384)
        if aligned_down
        else (4096, tuned_prefill_max_rows)
    )
    dense_down = (
        not long_only_down
        and down_min_rows <= rows <= down_max_rows
        and routed_rows >= experts * 256
    )
    thin_down = (
        not narrow_down
        and not checkpoint_tp1_down
        and not high_top_k_odd_down
        and (short_down_k or shape in GUARDED_DOWN_SHAPES)
        and 2048 <= rows <= 8192
        and experts * (64 if short_down_k else 96) <= routed_rows < experts * 256
    )
    wide_projection_shape = supports_wide_merged_gate(shape)
    long_wide_projection_shape = (
        wide_projection_shape
        and experts <= 240
        and hidden <= 4352
        and 704 <= intermediate <= 832
        and top_k <= 7
    )
    wide_down_max_rows = (
        65535
        if long_wide_projection_shape or shape in LONG_PREFILL_WIDE_DOWN_SHAPES
        else 32768
    )
    wide_exact_down = (
        wide_projection_shape
        and 4096 <= rows <= wide_down_max_rows
        and routed_rows >= experts * 128
    )
    small_expert_down = SMALL_EXPERT_DOWN_SCHEDULES.get(shape)
    if small_expert_down is not None:
        first_row, last_row, _ = small_expert_down
        guarded_down_window = first_row <= rows <= last_row
    elif wide_projection_shape:
        guarded_down_window = wide_exact_down
    else:
        guarded_down_window = dense_down or thin_down or dense_aligned_down
    if whole_k_down_available and supports_guarded_down(shape) and guarded_down_window:
        use_32_column_waves = (
            short_down_k and not narrow_down and small_expert_down is None
        )
        down_row_tiles = 2 if use_32_column_waves else 4
        if thin_down and routed_rows < experts * 96:
            down_row_tiles //= 2
        down_group_tiles = config.down_group_tiles
        if small_expert_down is not None:
            down_group_tiles = small_expert_down[2]
        elif narrow_down:
            down_group_tiles = 3
        elif thin_down or wide_exact_down:
            down_group_tiles = 4
        config = replace(
            config,
            down_waves=4 if use_32_column_waves else 2,
            down_wave_columns=32 if use_32_column_waves else 64,
            down_tail_wave_columns=32 if narrow_down else None,
            down_row_tiles=down_row_tiles,
            max_down_groups=(
                9
                if short_down_k
                else 8
                if checkpoint_tp1_down
                else config.max_down_groups
            ),
            down_group_tiles=down_group_tiles,
            odd_down_groups=True,
            wave_down_reduce=True,
            prioritize_down_slot_stores=True,
            group_major_down_slots=True,
            pack_down_slots=False,
            down_pipeline=replace(
                config.down_pipeline,
                skip_terminal_stage=(
                    checkpoint_tp1_down
                    or wide_exact_down
                    or small_expert_down is not None
                    or config.down_pipeline.skip_terminal_stage
                ),
                transpose_output=True,
                weight_path="decoded_lds",
                scale_only_exact_down=True,
                refine_down_activation_norm=intermediate >= 640,
                cooperative_down_weight_columns=8 if short_down_k else 0,
            ),
        )
        tiles_per_group = hidden // config.down_tile_n // config.down_groups(hidden)
        if shape not in GUARDED_DOWN_SHAPES and tiles_per_group > 6:
            config = replace(config, down_group_tiles=4)
        wide_column_shape = shape == (240, 4352, 832, 7) or (
            256 <= experts <= 320
            and 4096 <= hidden <= 4608
            and hidden % 512 == 0
            and 640 <= intermediate <= 768
            and top_k == 8
        )
        if wide_exact_down and wide_column_shape and routed_rows >= experts * 256:
            config = replace(config, widen_exact_down=True)
    elif 8192 <= rows <= 16384 and config.down_tile_n == 64 and narrow_down:
        config = replace(
            config,
            down_group_tiles=4,
            down_pipeline=replace(config.down_pipeline, transpose_output=True),
            group_major_down_slots=True,
            pack_down_slots=False,
        )
    wide_gate_max_rows = 65535 if long_wide_projection_shape else tuned_prefill_max_rows
    wide_merged_gate = (
        wide_projection_shape
        and 4096 <= rows <= wide_gate_max_rows
        and routed_rows >= experts * 128
    )
    checkpoint_tp1_merged_gate = (
        checkpoint_tp1_down and 16384 < rows <= tuned_prefill_max_rows
    )
    checkpoint_tp2_merged_gate = (
        shape == CHECKPOINT_TP2_MERGED_GATE_SHAPE
        and 8192 <= rows <= tuned_prefill_max_rows
    )
    adaptive_gate_tail = (
        early_shared_gate
        and config.max_gate_up_tiles == 1
        and 168 <= experts <= 224
        and 2816 <= hidden <= 3584
        and 512 <= intermediate <= 704
        and 6 <= top_k <= 8
    )
    if whole_k_gate_available and (
        extended_aligned
        or long_shared_gate
        or early_shared_gate
        or checkpoint_tp1_merged_gate
        or checkpoint_tp2_merged_gate
        or wide_merged_gate
    ):
        min_row_panels = 0
        if checkpoint_tp1_merged_gate:
            min_row_panels = 2
        elif adaptive_gate_tail or (
            (checkpoint_tp2_merged_gate or wide_merged_gate) and rows <= 16384
        ):
            min_row_panels = 1
        config = replace(
            config,
            waves=2,
            gate_up_row_tiles=8,
            gate_weight_cache_experts=0,
            down_waves=config.down_waves or config.waves,
            gate_up_pipeline=replace(
                config.gate_up_pipeline,
                whole_k_chain=True,
                weight_path="decoded_lds",
                transpose_output=True,
                expanded_register_k32_group=0,
                merge_register_row_tiles=False,
                lds_buffers=1,
                gate_hybrid_prefetch=0,
                gate_hybrid_row_panels=4,
                gate_adaptive_row_panels=min_row_panels,
            ),
        )
    return config


def can_pack_gate_scales(hidden: int, intermediate: int, experts: int) -> bool:
    """Bound the extra scale storage to a measured checkpoint shard."""
    scale_bytes = experts * 2 * intermediate * hidden // MX_BLOCK_K
    return (
        hidden >= 2048
        and intermediate >= 2 * K_CHUNK
        and experts >= 64
        and scale_bytes <= 16 * 1024**2
    )
