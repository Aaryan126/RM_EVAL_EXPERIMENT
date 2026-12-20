#!/bin/bash
#SBATCH --job-name=qwen17-ab
#SBATCH --partition=gpu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=h100-96:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=qwen17-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project folder}"
echo "Job ${SLURM_JOB_ID:?Missing Slurm job ID} started at $(date -u)"
mkdir -p runs
# Refuse accidental duplicate submissions using the same checkpoint paths.
exec 9>runs/training.lock
flock -n 9 || { echo 'Could not lock the run folder.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python=.venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c "from prepare import fetch; fetch('1.7B', True)"
for arm in A B; do
    echo "Starting $arm at $(date -u)"
    "$python" -u train_ab.py "$arm" --output runs
done
"$python" - <<'PY'
from pathlib import Path
from compare_ab import export_runs
temp = Path("qwen17-ab.zip.part")
export_runs(Path("runs"), temp)
temp.replace("qwen17-ab.zip")
PY
sha256sum qwen17-ab.zip > qwen17-ab.zip.sha256
echo "Finished both arms and exported results at $(date -u)"
