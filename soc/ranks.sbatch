#!/bin/bash
#SBATCH --job-name=qwen-ranks
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=07:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=ranks-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from ranks-43-44}"
exec 9>study.lock
flock -n 9 || { echo 'Study already running.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
# Use the same CUDA setting for both ranks as in the successful C retry.
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting rank study at $(date -u)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c "from prepare import fetch; fetch('1.7B', True)"
for seed in 43 44; do
    out="runs/$seed"
    echo "Seed $seed A rank 16 at $(date -u)"
    "$python" -u train_ab.py A --seed "$seed" --output "$out"
    echo "Seed $seed C rank 64 at $(date -u)"
    "$python" -u train_ab.py C --seed "$seed" --output "$out" --reference "$out/A/metrics.json"
done
"$python" - <<'PY'
from pathlib import Path
from zipfile import ZipFile
import json
from compare_ab import FILES
from prepare import digest

temp = Path("ranks-43-44.zip.part")
with ZipFile(temp, "w") as archive:
    for seed in (43, 44):
        for arm in ("A", "C"):
            folder = Path("runs") / str(seed) / arm
            report = json.loads((folder / "metrics.json").read_text())
            config = report["config"]
            if (config["seed"], config["arm"], report["updates"], report["reload_verified"]) != (seed, arm, 560, True):
                raise ValueError(f"Incomplete or incorrect run in {folder}")
            for name in FILES:
                if name != "metrics.json" and digest(folder / name) != report["files"][name]:
                    raise ValueError(f"Checksum mismatch in {folder / name}")
                archive.write(folder / name, f"{seed}/{arm}/{name}")
temp.replace("ranks-43-44.zip")
PY
sha256sum ranks-43-44.zip > ranks-43-44.zip.sha256
echo "Finished rank study at $(date -u)"
