#!/usr/bin/env bash
# The per-model launcher applies the memory cgroup and shared collection lock.
set -eu -o pipefail
cd -- "$(dirname -- "$0")/.."
: "${PRIMARY_GPU:?Set the single-card GPU UUID}"
: "${SECONDARY_GPU:?Set the second GPU UUID for 32B}"
[[ "$PRIMARY_GPU" != "$SECONDARY_GPU" && "$PRIMARY_GPU$SECONDARY_GPU" != *,* ]]
for alias in llama qwen gemma phi mistral large; do
    mask=$PRIMARY_GPU
    if [[ "$alias" == large ]]; then mask="$PRIMARY_GPU,$SECONDARY_GPU"; fi
    stats="results/gsm500/$alias.stats.json"
    trace="traces/gsm500/$alias.jsonl"
    peak="results/gsm500/$alias.cgroup_peak_bytes"
    revision=$(jq -er .revision ".models/$alias/source.json")
    if [[ -s "$trace" && -s "$stats" && -s "$peak" ]] &&
       [[ $(wc -l < "$trace") -eq 500 ]] &&
       jq -e --arg r "$revision" '.resolved_commit == $r and .questions == 500 and .max_tokens == 512
           and .dataset == "data/gsm500.jsonl" and .schema_version == "gsm-numeric-v3-strict-greedy"' "$stats" >/dev/null; then
        echo "$(date -Is) Already complete $alias"
        continue
    fi
    echo "$(date -Is) Starting $alias"
    CUDA_VISIBLE_DEVICES="$mask" bash scripts/collect_stage.sh gsm500 "$alias"
    echo "$(date -Is) Completed $alias"
done
