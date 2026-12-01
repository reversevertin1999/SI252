#!/usr/bin/env bash
# Recollect the 50-question pilot using the current full-vocabulary protocol.
# Historical top-20-only traces in traces/{qwen,phi}.jsonl remain available for CPU replay.
set -eu -o pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $# -eq 0 ]]; then set -- qwen phi; fi
for model in "$@"; do
    bash scripts/collect_stage.sh recheck "$model"
done
