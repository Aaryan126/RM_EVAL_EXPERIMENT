#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.tmp" PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR"
if [[ ! -e models ]]; then ln -s ../models models; fi
../.venv/bin/python benchmark_a.py prepare
python3 -m venv .venv-eval
python=.venv-eval/bin/python
"$python" -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$python" -m pip install ./vendor/reward-bench-*/
"$python" -m pip check
"$python" -m pip freeze > packages.txt
# Even --help imports CUDA libraries. Check the evaluator on the compute node.
echo 'Packages installed. Ready for sbatch.'
