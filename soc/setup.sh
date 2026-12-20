#!/bin/bash
# Run once as job preparation on xlogin. Keep compute on Slurm.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    python3 -m venv .venv || {
        echo 'Python venv unavailable. Check the SoC Python setup guide.' >&2
        exit 1
    }
fi
"$python" -m pip install --only-binary=:all: torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$python" -m pip install --only-binary=:all: -r requirements-train.txt
"$python" -m pip check
"$python" -c "from prepare import fetch; fetch('1.7B', False)"
"$python" -m pip freeze > packages.txt
echo 'Inputs ready. No job submitted.'
