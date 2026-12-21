#!/bin/bash
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=phase2-%x-%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from phase2}"
pair=${1:?Expected DE or FG}
case "$pair" in DE|FG) ;; *) exit 2 ;; esac
exec 9>"$pair.lock"
flock -n 9 || { echo "$pair already running" >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=1
python=../.venv/bin/python
echo "Starting $pair at $(date -u) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'from prepare import fetch; from evaluate_phase2 import suites, ties, Path; fetch("1.7B", True); ties.verify_adapter(Path("../runs/A"), suites()[-1])'
for arm in "${pair:0:1}" "${pair:1:1}"; do
    echo "Starting $arm at $(date -u)"
    "$python" -u train_ab.py "$arm" --output runs
done
echo "Starting validation at $(date -u)"
"$python" -u evaluate_phase2.py "$pair"
sha256sum "phase2-$pair.zip" > "phase2-$pair.zip.sha256"
echo "Finished $pair at $(date -u)"
