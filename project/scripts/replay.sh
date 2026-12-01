#!/usr/bin/env bash
# Install the CPU replay environment on first use and reproduce from archived traces.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export UV_PROJECT_ENVIRONMENT="$PWD/.venv" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
for tool in uv pdfinfo pdftoppm fc-match sha256sum; do
    if ! command -v "$tool" >/dev/null; then
        printf '%s is required (see README.md for system prerequisites).\n' "$tool" >&2
        exit 1
    fi
done
sha256sum --check --quiet frozen_inputs.sha256

if [[ ! -e .venv ]]; then
    uv venv --python 3.12 .venv
fi
if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))'; then
    echo 'The existing .venv must contain Python 3.12. A clean project copy can create one automatically.' >&2
    exit 1
fi

packages=(numpy scipy scikit-learn matplotlib threadpoolctl)
if ! .venv/bin/python - "${packages[@]}" <<'PY'
from importlib import metadata
from pathlib import Path
import sys
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    lock = dict(line.split("==", 1) for line in Path("requirements.lock").read_text().splitlines() if line)
    pending = list(sys.argv[1:])
    found = set()
    while pending:
        name = canonicalize_name(pending.pop())
        if name in found:
            continue
        dist = metadata.distribution(name)
        if dist.version != lock[name]:
            sys.exit(1)
        found.add(name)
        for entry in dist.requires or []:
            dep = Requirement(entry)
            if dep.marker is None or dep.marker.evaluate({"extra": ""}):
                pending.append(dep.name)
    from scipy import optimize
    from sklearn.linear_model import Ridge
    from matplotlib.backends import backend_agg
except (ImportError, KeyError, metadata.PackageNotFoundError):
    sys.exit(1)
PY
then
    uv pip install --python .venv/bin/python --constraint requirements.lock "${packages[@]}"
fi
exec uv run --no-sync python -B scripts/reproduce.py
