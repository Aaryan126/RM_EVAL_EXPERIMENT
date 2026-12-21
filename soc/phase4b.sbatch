#!/bin/bash
#SBATCH --job-name=rm-HI
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=phase4b-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from phase4b}"
exec 9>phase4b.lock
flock -n 9 || { echo "Phase 4B is already running" >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting Phase 4B at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; from prepare import fetch; fetch("1.7B", True); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
for arm in H I; do
    echo "Starting $arm at $(date -u)"
    "$python" -u train_ab.py "$arm" --seed 42 --output runs
    "$python" -u evaluate_phase4b.py "$arm"
    sha256sum "phase4b-$arm.zip" > "phase4b-$arm.zip.sha256"
    echo "Exported $arm at $(date -u)"
done
