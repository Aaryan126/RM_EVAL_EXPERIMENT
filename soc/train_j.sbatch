#!/bin/bash
#SBATCH --job-name=phase-J
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=phase-J-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from phase-j}"
exec 9>study.lock
flock -n 9 || { echo 'J already running.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting J study at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; from prepare import fetch; fetch("1.7B", True); assert torch.cuda.is_bf16_supported()'
for seed in 42 43 44; do
    echo "Starting J seed $seed at $(date -u)"
    folder="runs/$seed"
    name="repeat-J-$seed"
    if [[ "$seed" == 42 ]]; then
        folder=runs
        name=phase4b-J
    fi
    "$python" -u train_ab.py J --seed "$seed" --output "$folder"
    "$python" -u evaluate_phase4b.py J --seed "$seed"
    sha256sum "$name.zip" > "$name.zip.sha256"
    echo "Finished J seed $seed at $(date -u)"
done
