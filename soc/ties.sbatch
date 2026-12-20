#!/bin/bash
#SBATCH --job-name=ties-v1
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=ties-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from ties-v1}"
exec 9>ties.lock
flock -n 9 || { echo 'Evaluation already running.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
echo "Starting Ties at $(date -u)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
../.venv/bin/python -u evaluate_ties.py
../.venv/bin/python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from evaluate_ties import RUNS
temp = Path("ties-v1.zip.part")
with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
    for run in RUNS:
        archive.write(f"scores/{run}.json", f"{run}.json")
temp.replace("ties-v1.zip")
PY
sha256sum ties-v1.zip > ties-v1.zip.sha256
echo "Finished Ties at $(date -u)"
