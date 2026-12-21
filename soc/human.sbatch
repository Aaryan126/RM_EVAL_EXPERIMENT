#!/bin/bash
#SBATCH --job-name=rm-human
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=human-v1-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from human-v1}"
exec 9>human-v1.lock
flock -n 9 || { echo 'Human validation is already running.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
echo "Starting Human validation at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
../.venv/bin/python -u evaluate_human.py
sha256sum human-v1.zip > human-v1.zip.sha256
echo "Finished Human validation at $(date -u)"
