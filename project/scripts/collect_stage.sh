#!/usr/bin/env bash
# One model process per invocation, a single lock shared with the pilot launcher.
set -eu -o pipefail
cd -- "$(dirname -- "$0")/.."
stage=${1:?Expected recheck, smoke32, mmlu1000, gsm20 or gsm500}
alias=${2:?Expected a local model alias}
: "${CUDA_VISIBLE_DEVICES:?Choose one GPU or a comma-separated pair for the 32B model}"
[[ "$CUDA_VISIBLE_DEVICES" != *,*,* ]]
case "$stage" in
    recheck|smoke32) data=data/pilot.jsonl; warm=data/warmup.jsonl; task=mcq ;;
    mmlu1000) data=data/mmlu1000.jsonl; warm=data/mmlu_warmup.jsonl; task=mcq ;;
    gsm20) data=data/gsm20.jsonl; warm=data/gsm_warmup.jsonl; task=gsm8k ;;
    gsm500) data=data/gsm500.jsonl; warm=data/gsm_warmup.jsonl; task=gsm8k ;;
    *) exit 2 ;;
esac
model=$(jq -er '.repo' ".models/$alias/source.json")
mkdir -p .cache "results/$stage" "traces/$stage"
exec 9>.cache/pilot-collector.lock
flock 9
uv_bin=$(command -v uv)
systemd-run --user --expand-environment=no --quiet --pipe --wait --collect --working-directory="$PWD" \
    --property=MemoryMax=50000000000 --property=MemorySwapMax=0 \
    --setenv="CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --setenv=OMP_NUM_THREADS=4 --setenv=TOKENIZERS_PARALLELISM=false \
    --setenv=OPENBLAS_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
    --setenv="HF_HOME=$PWD/.cache/huggingface" --setenv=HF_HUB_OFFLINE=1 \
    --setenv="TRITON_CACHE_DIR=$PWD/.cache/triton" --setenv="CUDA_CACHE_PATH=$PWD/.cache/cuda" \
    /bin/bash -ec '
        stage=$1; alias=$2; model=$3; data=$4; warm=$5; task=$6; uv_bin=$7
        cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
        limit=$(cat "$cg/memory.max")
        [[ "$limit" != max && "$limit" -le 50000000000 ]]
        extra=()
        if [[ "$stage" == smoke32 ]]; then extra+=(--limit 10); fi
        "$uv_bin" run --no-sync python src/collect_traces.py --model ".models/$alias" --task "$task" \
            --model-name "$model" --dataset "$data" --warmup-data "$warm" \
            --out "traces/$stage/$alias.jsonl" --stats "results/$stage/$alias.stats.json" "${extra[@]}"
        cat "$cg/memory.peak" > "results/$stage/$alias.cgroup_peak_bytes"
    ' -- "$stage" "$alias" "$model" "$data" "$warm" "$task" "$uv_bin"
