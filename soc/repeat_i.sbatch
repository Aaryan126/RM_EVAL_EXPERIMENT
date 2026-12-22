#!/bin/bash
#SBATCH --job-name=repeat-I
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=repeat-I-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from repeat-i}"
exec 9>study.lock
flock -n 9 || { echo 'Repeat already running.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting repeats at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; from prepare import fetch; fetch("1.7B", True); assert torch.cuda.is_bf16_supported()'
for seed in 43 44; do
    echo "Starting I seed $seed at $(date -u)"
    "$python" -u train_ab.py I --seed "$seed" --output "runs/$seed"
    "$python" -u evaluate_phase4b.py I --seed "$seed"
    sha256sum "repeat-I-$seed.zip" > "repeat-I-$seed.zip.sha256"
    echo "Finished I seed $seed at $(date -u)"
done
