# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for O(1) tail-scan in MuseReasoningParser.is_reasoning_end."""

from __future__ import annotations

import time
import unittest
from collections.abc import Sequence

from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.reasoning.muse_reasoning_parser import (
    _FUNCTION_CALLS_OPEN,
    MuseReasoningParser,
)


class _FakeMuseTokenizer:
    """Minimal deterministic tokenizer supporting `<|start|>` as a special token."""

    def __init__(self, *, include_start_token: bool = True) -> None:
        tokens = [
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
            "system",
            "user",
            "assistant",
            "developer",
            " ",
            "to=self",
            "to=user",
            "to=search",
            "hello",
            "world",
            _FUNCTION_CALLS_OPEN,
            "<atem:invoke name=\"q\"/>",
            "</atem:function_calls>",
            "filler ",
            "assistant_extra",
        ]
        self._id_to_tok: dict[int, str] = dict(enumerate(tokens))
        self._vocab: dict[str, int] = {tok: i for i, tok in enumerate(tokens)}
        if not include_start_token:
            del self._vocab["<|start|>"]
        self.decoded_lengths: list[int] = []

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode_pieces(self, pieces: Sequence[str]) -> list[int]:
        rev = {v: k for k, v in self._id_to_tok.items()}
        return [rev[p] for p in pieces]

    def decode(self, token_ids: Sequence[int]) -> str:
        self.decoded_lengths.append(len(token_ids))
        return "".join(self._id_to_tok[i] for i in token_ids)


def _reference_is_reasoning_end(
    parser: MuseReasoningParser, tok: _FakeMuseTokenizer, input_ids: Sequence[int]
) -> bool:
    text = "".join(tok._id_to_tok[i] for i in input_ids)
    remainder = parser._tool_channel_remainder(text)
    return _FUNCTION_CALLS_OPEN in remainder or "<atem:invoke" in remainder


class TestMuseReasoningParserTailScan(unittest.TestCase):
    def _build_131k_multi_turn_prefix(self, tok: _FakeMuseTokenizer) -> list[int]:
        # System turn with ATEM example + prior assistant turn with real tool call
        # + 131,000 filler tokens to mimic a 128K resumed chat prompt.
        sys_turn = tok.encode_pieces(
            [
                "<|start|>",
                "system",
                "<|message|>",
                "to=search",
                "<|message|>",
                _FUNCTION_CALLS_OPEN,
                '<atem:invoke name="q"/>',
                "</atem:function_calls>",
                "<|eot|>",
            ]
        )
        prior_asst = tok.encode_pieces(
            [
                "<|start|>",
                "assistant",
                " ",
                "to=search",
                "<|message|>",
                _FUNCTION_CALLS_OPEN,
                '<atem:invoke name="q"/>',
                "</atem:function_calls>",
                "<|eom|>",
                "to=user",
                "<|message|>",
                "hello",
                "<|eot|>",
            ]
        )
        filler_id = tok.encode_pieces(["filler "])[0]
        user_turn = tok.encode_pieces(
            ["<|start|>", "user", "<|message|>", "hello", " ", "world", "<|eot|>"]
        )
        return sys_turn + prior_asst + [filler_id] * 131_000 + user_turn

    def test_exact_equivalence_across_both_profiles_and_edge_cases(self) -> None:
        tok = _FakeMuseTokenizer()
        prefix = self._build_131k_multi_turn_prefix(tok)

        cases: list[tuple[str, list[str], bool]] = [
            (
                "prompt_open_assistant_no_tools",
                ["<|start|>", "assistant", " ", "to=self", "<|message|>", "hello"],
                False,
            ),
            (
                "echoed_invoke_inside_closed_cot",
                [
                    "<|start|>",
                    "assistant",
                    " ",
                    "to=self",
                    "<|message|>",
                    _FUNCTION_CALLS_OPEN,
                    '<atem:invoke name="q"/>',
                    "<|eom|>",
                    "to=user",
                    "<|message|>",
                    "hello",
                ],
                False,
            ),
            (
                "echoed_invoke_inside_open_cot",
                [
                    "<|start|>",
                    "assistant",
                    " ",
                    "to=self",
                    "<|message|>",
                    '<atem:invoke name="q"/>',
                ],
                False,
            ),
            (
                "active_tool_channel_in_current_turn",
                [
                    "<|start|>",
                    "assistant",
                    " ",
                    "to=self",
                    "<|message|>",
                    "hello",
                    "<|eom|>",
                    "to=search",
                    "<|message|>",
                    _FUNCTION_CALLS_OPEN,
                    '<atem:invoke name="q"/>',
                ],
                True,
            ),
            (
                "active_tool_channel_after_unterminated_cot",
                [
                    "<|start|>",
                    "assistant",
                    " ",
                    "to=self",
                    "<|message|>",
                    "hello",
                    "to=search",
                    "<|message|>",
                    '<atem:invoke name="q"/>',
                ],
                True,
            ),
            (
                "non_assistant_role_prefix_collision",
                [
                    "<|start|>",
                    "assistant_extra",
                    "<|message|>",
                    "to=search",
                    "<|message|>",
                    _FUNCTION_CALLS_OPEN,
                ],
                False,
            ),
        ]

        for parser_cls in (MuseReasoningParser, MuseGlimmerReasoningParser):
            parser = parser_cls(tok)
            for name, tail_pieces, expected in cases:
                ids = prefix + tok.encode_pieces(tail_pieces)
                tok.decoded_lengths.clear()
                got = parser.is_reasoning_end(ids)
                ref = _reference_is_reasoning_end(parser, tok, ids)
                self.assertEqual(
                    got,
                    ref,
                    f"{parser_cls.__name__} mismatch on {name}: got={got}, ref={ref}",
                )
                if name != "non_assistant_role_prefix_collision":
                    self.assertEqual(
                        got,
                        expected,
                        f"{parser_cls.__name__} unexpected value on {name}",
                    )
                # Confirm we never decoded the 131K prefix in any of these cases!
                self.assertTrue(
                    all(length < 100 for length in tok.decoded_lengths),
                    f"{parser_cls.__name__} decoded too many tokens on {name}: "
                    f"{tok.decoded_lengths}",
                )
                # Verify streaming wrapper matches without copying/full decode.
                tok.decoded_lengths.clear()
                got_stream = parser.is_reasoning_end_streaming(tuple(ids), ())
                self.assertEqual(got_stream, ref)
                self.assertTrue(
                    all(length < 100 for length in tok.decoded_lengths),
                    f"{parser_cls.__name__} streaming decoded too many tokens",
                )

    def test_no_start_markers_fallback_and_missing_vocab_token(self) -> None:
        filler_pieces = ["filler "] * 300
        tool_tail = ["to=search", "<|message|>", _FUNCTION_CALLS_OPEN]
        plain_tail = ["to=self", "<|message|>", _FUNCTION_CALLS_OPEN]

        for include_start in (True, False):
            tok = _FakeMuseTokenizer(include_start_token=include_start)
            for parser_cls in (MuseReasoningParser, MuseGlimmerReasoningParser):
                parser = parser_cls(tok)
                for tail in (tool_tail, plain_tail):
                    ids = tok.encode_pieces(filler_pieces + tail)
                    got = parser.is_reasoning_end(ids)
                    ref = _reference_is_reasoning_end(parser, tok, ids)
                    self.assertEqual(got, ref)

    def test_131k_resume_latency_under_5ms(self) -> None:
        tok = _FakeMuseTokenizer()
        prefix = self._build_131k_multi_turn_prefix(tok)
        ids = prefix + tok.encode_pieces(["<|start|>", "assistant"])
        self.assertGreater(len(ids), 131_000)

        for parser_cls in (MuseReasoningParser, MuseGlimmerReasoningParser):
            parser = parser_cls(tok)
            # Prime lazy vocab lookup once.
            self.assertFalse(parser.is_reasoning_end(ids))
            t0 = time.perf_counter()
            for _ in range(2):
                self.assertFalse(parser.is_reasoning_end(ids))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(
                elapsed_ms,
                5.0,
                f"{parser_cls.__name__} 2x 131K is_reasoning_end took "
                f"{elapsed_ms:.2f} ms (expected < 5 ms)",
            )


if __name__ == "__main__":
    unittest.main()
