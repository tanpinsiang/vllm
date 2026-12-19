# R9700 PP2 fallback

Historical runs before H15. 30 real prompts per concurrency, greedy, 256 output tokens each. All returned 7,680 tokens. Every run used prefix caching and max-logprobs 5. Timed requests did not ask for logprobs. Concurrencies shared a server. These runs do not meet H15 timing rules.

|Run|c|MTP|Output tok/s|TPOT ms|
|---|---:|---:|---:|---:|
|rb-final0|1|0|40.35|24.36|
|rb-final0|4|0|120.71|30.52|
|rb-final0|8|0|202.16|36.13|
|rb-fast1|1|1|53.97|18.02|
|rb-fast1|4|1|170.19|21.44|
|rb-fast1|8|1|277.93|25.98|
|rb-final2|1|2|55.60|17.45|
|rb-final2|4|2|159.22|22.95|
|rb-final2|8|2|258.42|27.52|
|rb-shared2|1|2|61.75|15.67|
|rb-shared2|4|2|178.52|20.61|
|rb-shared2|8|2|282.10|25.18|

MTP uses the INT4 draft head and a 21/19 split. The two MTP2 runs used 1,536 and 1,040 MiB KV respectively. Warmup also differed. Only the latter fit prompt scoring. See intelbro ~/nc48/args/rb-q2.sh.
