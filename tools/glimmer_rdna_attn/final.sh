#!/bin/bash
cd /w; export TRITON_CACHE_DIR=/w/cache/tri
{ rocm-smi --showperflevel --showclocks 2>/dev/null || true; } > out/state0.txt
python exact.py run sof 'd_*|db_*|p_*' > out/exactf.txt 2>&1
for m in win causal future merge pwin; do python exact.py run mut/so_$m '*' mutant; done > out/mutants.txt 2>&1
VLLM_ROCM_RDNA_ATTN_GLIMMER=1 PYTHONPATH=/w python intree.py ext/rocm_rdna_1100.so > out/intree_on.txt 2>&1
VLLM_ROCM_RDNA_ATTN_GLIMMER=0 PYTHONPATH=/w python intree.py ext/rocm_rdna_1100.so > out/intree_off.txt 2>&1
for a in T H H T T H H T T H H T; do python abba.py $a; done 2>/dev/null > out/abba.txt
{ rocm-smi --showperflevel --showclocks 2>/dev/null || true; } > out/state1.txt
