#!/bin/bash
#SBATCH --job-name=rb2-A
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=rb2-A-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the evaluation directory}"
candidate=${1:-A}
exec 9>eval.lock
flock -n 9 || exit 1
[[ ! -e report.json ]] || { echo 'Report already exists.' >&2; exit 1; }
unset HF_TOKEN
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "Starting $candidate at $(date -u) on $(hostname)"
python=../.venv/bin/python
"$python" benchmark_a.py prepare --candidate "$candidate"
.venv-eval/bin/python -m pip freeze > packages.txt
.venv-eval/bin/python vendor/reward-bench-*/scripts/run_v2.py --help >/dev/null
"$python" -u benchmark_a.py merge --candidate "$candidate"
.venv-eval/bin/python -u checked_eval.py vendor/reward-bench-*/scripts/run_v2.py \
    --model "candidate-$candidate" --dataset data/eval/reward-bench-2 \
    --torch_dtype bfloat16 --attn_implementation sdpa --max_length 2048 \
    --batch_size 16 --do_not_save --disable_beaker_save | tee scores.log
"$python" benchmark_a.py report --candidate "$candidate" > report.json.part
mv report.json.part report.json
cat report.json
