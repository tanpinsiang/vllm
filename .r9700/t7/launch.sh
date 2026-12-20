#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash launch.sh c4 /path/to/NemoChonk-Nano-95B-A7B-Preview [real|gate|forced]
# A c4ar key uses the same resources and graphs as c4 with speculation disabled.
set -euo pipefail
key=${1:?specify c1, c2, c4, c8 or c16}
model=${2:?specify the released snapshot}
job=${3:-real}

export GPU_MAX_HW_QUEUES=1 VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES=134217728
export VLLM_ROCM_RDNA_INVARIANT=1 VLLM_ROCM_USE_RDNA_FUSED_MQA_PREFILL=1
export HIP_FORCE_DEV_KERNARG=1 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export VLLM_ROCM_LOSSLESS_PACK=0 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
export ROCPROFILER_REGISTER_ENABLED=0 SPT_NOENV=1 VLLM_SKIP_P2P_CHECK=1
export VLLM_ROCM_RDNA_ALLREDUCE=auto
# Only enable reuse for launch-only repeats on unchanged source.
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
unset DEBUG_HIP_FORCE_GRAPH_QUEUES
unset VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE VLLM_TRITON_FORCE_FIRST_CONFIG

n=16 kv=960
case ${key%ar} in
    c1)
        export VLLM_ROCM_RDNA_ALLREDUCE=shm
        n=4 kv=880 depth=3 ;;
    c2|c4|c8) depth=2 ;;
    c16) depth=0 ;;
    *) echo "Unknown key: $key" >&2; exit 2 ;;
esac
if [[ $key == *ar ]]; then depth=0; fi

args=()
lp=0 det='' reject=''
case $job in
    real) ;;
    gate|forced)
        # The campaign validation worker limits prompt projection chunks to 128.
        set -a
        # shellcheck disable=SC1090
        source "${VAL_ENV:?path to val-ff.env}"
        set +a
        [[ $VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE:$VLLM_TRITON_FORCE_FIRST_CONFIG == 0:1 ]]
        args+=(--worker-cls "${VAL_WORKER:-vworker.ValidationWorker}")
        export VLLM_DISABLE_COMPILE_CACHE=1
        lp=5
        det=',"inductor_compile_config":{"deterministic":true}'
        if [[ $job == forced ]]; then
            (( depth > 0 )) || { echo 'Forced rejection requires MTP' >&2; exit 2; }
            zeros=0.0
            for ((i=1; i<depth; i++)); do zeros+=,0.0; done
            reject=',"rejection_sample_method":"synthetic"'
            reject+=',"synthetic_acceptance_rates":['"$zeros"']'
        fi ;;
    *) echo "Unknown job: $job" >&2; exit 2 ;;
esac
if (( depth )); then
    spec='{"method":"mtp","num_speculative_tokens":'"$depth"
    spec+=',"draft_lm_head_quantization":"int4_per_group_32_asym"'
    args+=(--speculative-config "$spec$reject}")
fi
sizes=$(seq -s, 1 "$n")
config='{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY"'
config+=',"decode_cudagraph_capture_request_sizes":['"$sizes"']'"$det"'}'
exec python -m vllm.entrypoints.cli.main serve "$model" --served-model-name nemochonk \
    --host 127.0.0.1 --port 28000 --tokenizer-mode mistral --config-format mistral \
    --load-format mistral --reasoning-parser mistral --tool-call-parser mistral \
    --enable-auto-tool-choice --tensor-parallel-size 2 --max-model-len 10240 \
    --max-num-batched-tokens 4096 --max-num-seqs "$n" --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image":0}' --no-enable-prefix-caching --max-logprobs "$lp" \
    --kv-cache-memory-bytes "$((kv*1048576))" "${args[@]}" --compilation-config "$config"
