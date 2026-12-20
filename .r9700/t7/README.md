# NemoChonk Nano on two R9700 GPUs

This launch policy targets `82651a5ad8`. It leaves the vLLM implementation unchanged. Use both gfx1201 GPUs, the released snapshot and the ROCm environment with matching vLLM extensions. Keep the invariant target path, separate output stream and 128 MiB skinny GEMM guard. The target head stays BF16. Only the draft head uses asymmetric INT4 in groups of 32.

```bash
bash .r9700/t7/launch.sh c8 "$SNAP"
```

Choose `c1`, `c2`, `c4`, `c8` or `c16` for the expected concurrency. Run one server per measurement. The client controls admission. The c1 preset uses four sequence slots, 880 MiB of KV per GPU and the host-mapped collective. Other presets use 16 slots, 960 MiB of KV per GPU and automatic transport. Verify that both workers selected push. The maximum context is 10,240 with a 4,096-token batch budget.

Append `ar` to a key for a matched autoregressive control. Optional jobs `gate` and `forced` require the campaign's `VAL_ENV` file and validation worker on the Python path. Set `VAL_WORKER` if its qualified name differs from `vworker.ValidationWorker`. The forced job needs an MTP key and injects zero acceptance at all draft positions. Use the default job for timing.

## Recommended real workload

| c | Depth | Starts | Total tok/s | Mean TPOT ms | Mean TTFT ms | Emitted per step | Acceptance by position |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 3 | 2 | 145.29 | 6.548 | 92.15 | 2.339 | 67.76%, 41.90%, 24.25% |
| 2 | 2 | 2 | 237.17 | 7.798 | 114.46 | 2.120 | 68.63%, 43.33% |
| 4 | 2 | 4 | 369.28 | 9.784 | 149.03 | 2.120 | 68.67%, 43.29% |
| 8 | 2 | 4 | 528.85 | 13.437 | 196.97 | 2.121 | 68.70%, 43.35% |
| 16 | 0 | 2 | 687.78 | 20.706 | 310.52 | 1.000 | AR |

Rates and latency columns use medians across the indicated fresh starts. At c4 and c8 the starts are the default controls from both clean feature comparisons. Both features were disabled. The other three rows use the controls from the depth and graph comparisons. Every point uses the same 3,133 input tokens and 7,680 generated tokens. No separate BetterBench or 64K result is claimed here.

## What changed on 20 December

The serving code remains at `82651a5ad8`. The campaign uses two R9700 cards in TP2 with the invariant target path. The decode comparison uses ordinary admission. Each timing point is a fresh server with two warmups and 30 real prompts, 7,680 completion tokens in total. Throughput includes time to first token. TPOT is the mean per output token after the first. The order is A1, B1, B2, A2. Each arm's rate is the mean of its two starts.

| Test | c | A1 | B1 | B2 | A2 | A → B tok/s | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected rows | 1 | 145.42 | 145.96 | 146.17 | 145.22 | 145.32 → 146.07 | +0.52% |
| Selected rows | 2 | 237.08 | 238.99 | 238.65 | 236.97 | 237.03 → 238.82 | +0.76% |
| Selected rows | 4 | 368.97 | 370.71 | 370.66 | 368.22 | 368.60 → 370.68 | +0.57% |
| Selected rows | 8 | 527.36 | 533.98 | 532.62 | 529.59 | 528.47 → 533.30 | +0.91% |
| Selected rows | 16 | 588.75 | 682.29 | 689.02 | 682.66 | 635.70 → 685.65 | +7.86% |
| Selected rows repeat | 16 | 684.36 | 683.77 | 688.96 | 677.01 | 680.68 → 686.37 | +0.84% |
| Local argmax | 1 | 145.24 | 145.77 | 145.94 | 145.29 | 145.26 → 145.85 | +0.41% |
| Local argmax | 2 | 236.98 | 238.23 | 238.05 | 237.22 | 237.10 → 238.14 | +0.44% |
| Local argmax | 4 | 370.92 | 371.91 | 372.63 | 369.60 | 370.26 → 372.27 | +0.54% |
| Local argmax | 8 | 530.48 | 532.63 | 532.00 | 528.12 | 529.30 → 532.32 | +0.57% |
| Local argmax | 16 | 683.19 | 691.11 | 690.99 | 680.50 | 681.84 → 691.05 | +1.35% |
| AR → MTP2 | 16 | 681.84 | 680.08 | 683.36 | 693.72 | 687.78 → 681.72 | −0.88% |
| MTP2 → MTP3 | 2 | 237.27 | 235.03 | 235.55 | 237.08 | 237.17 → 235.29 | −0.79% |
| Decode-only → piecewise prefill | 1 | 145.15 | 70.75 | 70.78 | 145.43 | 145.29 → 70.76 | −51.30% |

Selected-row drafting and local argmax were tested separately against the default drafter on MTP3 at c1 and MTP2 elsewhere. Both missed the 1% cutoff through c8. Both features, alone and together, matched all 94 prompt records at c1, c4 and c8. Combined c8 with forced rejection accepted zero of 47,176 verified tokens and matched all 94 records. The measured local argmax saving in isolation was 19–187 µs per push exchange at widths 1–16. Its microbenchmark stalled during teardown after saving the measurements.

At c4 the first selected-row block overlapped a separate test. The table uses the clean repeat. Both c16 selected-row blocks are shown because the first included a slow control. Across all four starts per arm, its median gain was 0.96%. The local argmax gain at c16 failed the parity requirement. MTP2 with the normal gather matched 91/94 ID sequences and 90/94 logprob records. With local argmax it matched 93/94 and 90/94. Different prompts failed. The cause remains unresolved. Revisit c16 drafting only after reproducing and isolating the first mismatching verification window. Plain c16 passed.

The parity client submitted consecutive groups up to the stated width without pausing the server. It compared all prompt IDs, generated IDs, chosen logprobs and top-five maps against serial AR. The throughput client ran the separate 30-prompt workload with ordinary admission.

Both piecewise prefill starts failed the acceptance check. The five capture sizes were 32, 64, 104, 128 and 416. TTFT fell to 45.33 ms, but acceptance at every position fell to zero and TPOT rose to 14.01 ms. The two B rates are diagnostic only. Retain full decode graphs. Docker ownership polling had a gap during c1 A2. Both ranks and both cards' clocks, power and temperatures were recorded throughout the measured intervals.

## Validation

All five serving rows and the plain AR controls at c1, c4 and c8 passed both gates under val-ff and deterministic Inductor. The prompt comparison covered 126,498 positions with −0.001458 nats overall drift. The H20 scorer covered 23,682 generated tokens with 97.2469% top-1 agreement and 0.006638 top-five KL. There were no skipped, missing or nonfinite positions. Both ranks passed the runtime precision inventory.

All eight generation files matched serial AR byte for byte across the 94 prompts, including generated token IDs, chosen logprobs and top-five maps. Twelve prompts reached contexts beyond 2,048 tokens. The longest prompt plus completion reached 3,262. These checks cover the tested admissions only. The c16 MTP2 trials are excluded.
