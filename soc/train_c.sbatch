#!/bin/bash
#SBATCH --job-name=qwen17-c
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=qwen17-c-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the rank64 folder}"
exec 9>train.lock
flock -n 9 || { echo 'C is already running.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python=../.venv/bin/python
echo "Starting C at $(date -u)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c "from prepare import fetch; fetch('1.7B', True)"
"$python" -u train_ab.py C --output runs --reference ../runs/A/metrics.json
"$python" - <<'PY'
from pathlib import Path
from zipfile import ZipFile
from compare_ab import FILES
temp = Path("qwen17-c.zip.part")
with ZipFile(temp, "w") as archive:
    for name in FILES:
        archive.write(Path("runs/C") / name, f"C/{name}")
temp.replace("qwen17-c.zip")
PY
sha256sum qwen17-c.zip > qwen17-c.zip.sha256
echo "Finished C at $(date -u)"
