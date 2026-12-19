# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Estimate lossless BF16 storage from a consolidated Nano checkpoint.

Read unscaled decoder matrices in chunks. Count 4 bytes per tile for the
exponent base and payload offset, and full BF16 for out-of-window tiles.
For entropy coding use one model per tensor and 8 sign/mantissa bits.
"""

import argparse
import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def tensors(root):
    index = {}
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name, entry in header.items():
            if name != "__metadata__":
                index[name] = (path, size + 8, entry)
    for name, (path, base, entry) in index.items():
        if name != "output.weight" and not name.startswith("layers."):
            continue
        if entry["dtype"] != "BF16" or len(entry["shape"]) != 2:
            continue
        if name.removesuffix("weight") + "qscale_weight" in index:
            continue
        label = name.split(".", 2)[2] if name.startswith("layers.") else name
        lo, hi = entry["data_offsets"]
        yield (
            label.removesuffix(".weight"),
            np.memmap(
                path, mode="r", dtype="<u2", offset=base + lo, shape=(hi - lo) // 2
            ),
        )


def entropy_bits(hist):
    counts = hist[hist > 0]
    n = int(counts.sum())
    heap = counts.tolist()
    heapq.heapify(heap)
    huffman = 0
    while len(heap) > 1:
        total = heapq.heappop(heap) + heapq.heappop(heap)
        huffman += total
        heapq.heappush(heap, total)
    # Approximate rANS payload by cross entropy at 12-bit precision.
    freq = np.maximum(1, np.rint(counts * 4096 / n).astype(np.int64))
    freq[counts.argmax()] += 4096 - freq.sum()
    rans = np.ceil(counts @ np.log2(4096 / freq))
    return [n * 8 + rans + 256 * 16 + 32, n * 8 + huffman + 256 * 8]


def analyze(data):
    hist = np.zeros(256, dtype=np.int64)
    windows = np.zeros((2, 2), dtype=np.int64)
    packed = 0
    for start in range(0, len(data), 1 << 23):
        exps = (data[start : start + (1 << 23)] >> 7).astype(np.uint8)
        hist += np.bincount(exps, minlength=256)
        blocks = exps.reshape(-1, 64)
        base = blocks.max(1)
        raw = np.count_nonzero(((base - blocks.min(1)) >= 16) | (base == 255))
        packed += len(exps) * 12 + len(blocks) * 8 + raw * 64 * 16
        for i, size in enumerate((128, 256)):
            tiles = exps.reshape(-1, size)
            span = tiles.max(1) - tiles.min(1)
            for j, width in enumerate((16, 32)):
                count = np.count_nonzero(span < width)
                windows[i, j] += (
                    32 * len(tiles) + 16 * len(exps) - count * size * (4 - j)
                )
    return hist, [16 * len(data), *windows.flat, *entropy_bits(hist), packed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    bits = defaultdict(lambda: np.zeros(8))
    hists = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    for label, data in tensors(args.root):
        hist, sizes = analyze(data)
        hists[label] += hist
        bits[label] += sizes
        bits["total"] += sizes
    print("class raw_MB savings_% 16/128 32/128 16/256 32/256 rANS Huffman bf16x12/64")
    for label, row in sorted(bits.items()):
        print(label, row[0] / 8e6, *(100 - 100 * row[1:] / row[0]).round(3))
    for label, hist in sorted(hists.items()):
        print(label, {int(k): int(hist[k]) for k in hist.nonzero()[0]})


if __name__ == "__main__":
    main()
