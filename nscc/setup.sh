#!/bin/bash
# Prepare dependencies and weights before requesting a GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
module load miniforge3
if [[ ! -x .env-nscc/bin/python ]]; then
    conda create -y -p "$PWD/.env-nscc" python=3.12 pip
fi
python="$PWD/.env-nscc/bin/python"
"$python" -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
"$python" -m pip install --no-cache-dir -r requirements-train.txt
"$python" -m pip check
"$python" -c "from prepare import fetch; fetch('1.7B', False)"
echo "Setup finished. No GPU job submitted."
