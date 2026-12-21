#!/bin/bash
#SBATCH --job-name=rm-phase1
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=phase1-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from phase1}"
exec 9>phase1.lock
flock -n 9 || { echo 'Phase 1 is already running.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
echo "Starting Phase 1 at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
../.venv/bin/python -u evaluate_phase1.py
sha256sum phase1.zip > phase1.zip.sha256
echo "Finished Phase 1 at $(date -u)"
