#!/usr/bin/env bash
# Run after preparing the data and checking the 50-question prompt retest.
set -eu -o pipefail
cd -- "$(dirname -- "$0")/.."
: "${PRIMARY_GPU:?Set the primary GPU UUID}"
: "${SECONDARY_GPU:?Set a distinct second GPU UUID for the layer-sharded large model}"
[[ "$PRIMARY_GPU" != "$SECONDARY_GPU" && "$PRIMARY_GPU$SECONDARY_GPU" != *,* ]]
run() {
    local stage=$1 alias=$2 expected=$3 mask="$PRIMARY_GPU"
    if [[ "$alias" == large ]]; then mask="$PRIMARY_GPU,$SECONDARY_GPU"; fi
    local stats="results/$stage/$alias.stats.json" trace="traces/$stage/$alias.jsonl"
    local revision
    until [[ -s ".models/$alias/source.json" ]]; do sleep 5; done
    revision=$(jq -er .revision ".models/$alias/source.json")
    if [[ -s "$stats" && -s "$trace" && -s "results/$stage/$alias.cgroup_peak_bytes" ]] &&
       [[ $(wc -l < "$trace") -eq "$expected" ]] &&
       jq -e --arg rev "$revision" --argjson n "$expected" '.resolved_commit == $rev and .questions == $n' "$stats" >/dev/null; then
        echo "Already complete $stage $alias"
        return
    fi
    echo "$(date -Is) Starting $stage $alias"
    CUDA_VISIBLE_DEVICES="$mask" bash scripts/collect_stage.sh "$stage" "$alias"
    echo "$(date -Is) Completed $stage $alias"
}
run recheck phi 50
run recheck qwen 50
uv run --no-sync src/compare_prefill.py
jq -e '.phi.final.valid > .phi.original.valid and .phi.final.mean_mass > .phi.original.mean_mass_upper_bound' \
    results/recheck/paired_summary.json >/dev/null
run smoke32 large 10
jq -e '.questions == 10 and .host_process_peak_rss_bytes < 50000000000 and .gpu_process_peak_bytes > 0' \
    results/smoke32/large.stats.json >/dev/null
for alias in qwen phi llama gemma mistral large; do run mmlu1000 "$alias" 1000; done
for alias in qwen phi llama gemma mistral large; do run gsm20 "$alias" 20; done
