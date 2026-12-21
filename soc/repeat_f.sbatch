#!/bin/bash
#SBATCH --job-name=repeat-F
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=repeat-F-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from repeat-f}"
exec 9>study.lock
flock -n 9 || { echo 'Repeat already running.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting repeats at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sha256sum -c inputs.sha256
"$python" -c 'from prepare import fetch; fetch("1.7B", True)'
for seed in 43 44; do
    echo "Starting F seed $seed at $(date -u)"
    "$python" -u train_ab.py F --seed "$seed" --output "runs/$seed"
    "$python" -u evaluate_phase2.py F --seed "$seed"
    sha256sum "repeat-F-$seed.zip" > "repeat-F-$seed.zip.sha256"
    echo "Finished F seed $seed at $(date -u)"
done
