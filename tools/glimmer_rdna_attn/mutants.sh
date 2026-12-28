#!/bin/bash
# broken copies: each must fail exact.py
cd /w; rm -rf mut; mkdir -p mut
mk() { mkdir -p mut/$1; cp src/rdna_* mut/$1/; sed -i "$2" mut/$1/$3; cmp -s src/$3 mut/$1/$3 && echo "MUTATION $1 DID NOT APPLY"; grep "$4" sweepf.txt > mut/$1.txt; SRC=/w/mut/$1 J=4 python -I gen.py mut/$1.txt mut/so_$1 gfx1100; }
mk win 's/if (key < context + rowToken\[rt\] - (kWindow - 1))/if (key < context + rowToken[rt] - kWindow)/' rdna_decode_attn.cu ' d_128_32_2_2048_16_' &
mk causal 's/const bool causal = key <= lastKey;/const bool causal = key <= lastKey + 1;/' rdna_decode_attn.cu ' d_128_32_2_0_16_' &
mk future 's/if (start < end \&\& start <= position \&\& position <= end)/if (false)/' rdna_decode_attn.cu ' d_128_32_8_2048_16_' &
mk merge 's/numerator += weight \* segAcc\[s\];/numerator += (s ? weight : 1.f) * segAcc[s];/' rdna_decode_attn.cu ' d_128_32_2_0_4_' &
mk pwin 's/kWindow ? max(0, context + firstToken - (kWindow - 1)) : 0;/kWindow ? max(0, context + firstToken - (kWindow - 17)) : 0;/' rdna_prefill_attn.cu ' p_128_32_2_2048_' &
wait
