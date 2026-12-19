# R9700 TP2 WIP

On two gfx1201 cards, the PCIe push backend with BF16 activations and FP8
KV cache passed the prompt and decode gates. The target head stayed BF16.
Only the MTP draft head used INT4. The following results cover 30 greedy
prompts and 7,680 output tokens per fresh server. Each cell gives end-to-end
output tokens per second and mean TPOT in ms.

| Concurrency | PP2 MTP2 | TP2 MTP2 | TP2 plain |
| ---: | ---: | ---: | ---: |
| 1 | 60.44 / 15.911 | 139.07 / 6.778 | — |
| 4 | 167.45 / 22.082 | 217.95 / 16.729 | 270.73 / 13.381 |
| 8 | 262.10 / 26.904 | 361.10 / 19.399 | 403.58 / 17.288 |
| 16 | 398.22 / 33.431 | 519.30 / 26.132 | 629.55 / 22.571 |

The table uses the faster PP2 c4 rerun after an acceptance collapse.
MTP2 performance varied across restarts. A matched pair of c8 diagnostic
runs took 25.09 and 34.88 ms across 73 target reductions, including the
compute between calls. Only 1.72 ms of the gap was inside reductions.

The MTP3 native run completed 160 requests with a weighted decode rate
of 152.36 tok/s. It scored 97.06% prompt top-1 over 126,498 tokens and
97.09% decode top-1 with KL 0.006820 over 23,744 tokens. Strict greedy
parity against plain decoding failed on 10 of 94 prompts. The earliest
difference occurred at context 2,083.
