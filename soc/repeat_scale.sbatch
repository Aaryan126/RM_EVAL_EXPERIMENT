#!/bin/bash
#SBATCH --job-name=repeat-KL
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=13:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=repeat-KL-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from scale-repeats}"
exec 9>study.lock
flock -n 9 || { echo 'Scale job already running.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting K and L at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; from prepare import fetch; fetch("1.7B", True); assert torch.cuda.is_bf16_supported()'
for seed in 43 44; do
    for arm in K L; do
        name="repeat-$arm-$seed"
        if [[ -f "$name.zip.sha256" ]] && sha256sum -c "$name.zip.sha256"; then
            echo "Already exported $name"
            continue
        fi
        echo "Starting $arm seed $seed at $(date -u)"
        "$python" -u train_ab.py "$arm" --seed "$seed" --output "runs/$seed"
        "$python" -u evaluate_phase4b.py "$arm" --seed "$seed"
        sha256sum "$name.zip" > "$name.zip.sha256"
        echo "Exported $name at $(date -u)"
    done
done
