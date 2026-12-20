"""Create a small GPU notebook and a private, checksummed upload for the approved pilot."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
INPUTS = [
    "requirements.txt",
    "requirements-train.txt",
    "assets.json",
    "prepare.py",
    "smoke.py",
    "train_ab.py",
    "ranking.py",
    "compare_ab.py",
    "data/pilot/report.json",
    "data/pilot/train.jsonl",
    "data/pilot/validation.jsonl",
]


def build():
    output = ROOT / "outputs/colab"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "qwen17-input.zip"
    report = json.loads((ROOT / "data/pilot/report.json").read_text())
    with ZipFile(archive, "w") as bundle:
        for name in INPUTS:
            data = (ROOT / name).read_bytes()
            if name.endswith(".jsonl"):
                expected = report[Path(name).stem]["sha256"]
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Pilot checksum mismatch: {name}")
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    cells = []

    def add(kind, text):
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        """# Qwen3-1.7B · Reward model A/B

Before connecting, check that you are using a **free account with zero compute units**. A T4 can consume units on an account with a balance. Choose a free T4 under Runtime → Change runtime type. Stop if Colab requests compute units. Run all cells.

Connect your own Drive when prompted. Choose **qwen17-input.zip** from the same folder as this notebook. The input and resumable checkpoints stay in your private Drive. Use the same notebook after a disconnect. Keep the notebook and Drive folder private.

Both runs use the same starting weights, data and order. A ranks preferred answers above rejected ones. B also penalizes variance among equally valid answers with weight 0.1. Neither run uses RewardBench 2.""",
    )
    add(
        "code",
        """from pathlib import Path
from google.colab import drive, files
import hashlib, os, subprocess, sys, torch, zipfile, shutil

via_cli = os.environ.get("QWEN17_CLI") == "1"
if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
    raise RuntimeError("Select a free T4 GPU. No paid fallback is configured.")
print(torch.cuda.get_device_name())
if not via_cli:
    drive.mount("/content/drive")
if not Path("/content/drive/MyDrive").is_dir():
    raise RuntimeError("Connect Drive to keep resumable checkpoints.")
"""
        + f'''checksum = "{checksum}"
'''
        + """root = Path("/content/drive/MyDrive/Qwen17-Reward") / checksum[:12]
root.mkdir(parents=True, exist_ok=True)
work = Path("/content/qwen17") / checksum[:12]
work.mkdir(parents=True, exist_ok=True)
archive = root / "qwen17-input.zip"
if via_cli:
    transfer = next(p for p in (Path("/content"), Path("/")) if (p / "qwen17-input.0").exists())
if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
    if via_cli:
        payload = b"".join((transfer / f"qwen17-input.{i}").read_bytes() for i in range(2))
    else:
        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError("Choose only qwen17-input.zip")
        payload = next(iter(uploaded.values()))
        del uploaded
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("The upload does not match this notebook. Use the matching input ZIP.")
    archive.write_bytes(payload)
    del payload
with zipfile.ZipFile(archive) as bundle:
    bundle.extractall(work)
print("Input verified. Checkpoints will be saved in", root)
""",
    )
    add(
        "markdown",
        """## Set up the GPU runtime

Keep Colab's GPU build of PyTorch. Fetch only the pinned Qwen3-1.7B files. The following cells stop if a check fails.""",
    )
    add(
        "code",
        """def run(*args):
    # Colab CLI forwards notebook output. A child process can otherwise print only to the VM.
    with subprocess.Popen(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as job:
        for line in job.stdout:
            print(line, end="", flush=True)
        if job.wait():
            raise subprocess.CalledProcessError(job.returncode, args)

python = str(work / ".env-ab/bin/python")
run(sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", ".env-ab")
run(sys.executable, "-m", "pip", "--python", python, "install", "-q", "-r", "requirements-train.txt")
run(python, "-c", "from prepare import fetch; fetch('1.7B', False)")
def train(arm):
    run(python, "-u", "train_ab.py", arm, "--output", str(root))
""",
    )
    add(
        "markdown",
        """## GPU and checkpoint check

Run a disposable update on the longest training prompt and a Ties group. Check that the weights can be recovered. This update is discarded before A and B.""",
    )
    add("code", 'train("probe")')
    for arm, title in (("A", "Pairwise ranking"), ("B", "Pairwise ranking plus the Ties penalty")):
        add(
            "markdown",
            f"""## {arm} · {title}

One epoch takes 560 optimizer updates. The first save is at update 1. Later saves replace it every 25 updates and at the end. If disconnected, reconnect to a free T4 and run all cells. Completed runs are skipped. Validation runs on the reloaded adapter.""",
        )
        add("code", f'train("{arm}")')
    add(
        "markdown",
        """## Download both experiments

The ZIP contains both adapters and their scoring heads, validation scores, training losses and metrics. It excludes prompts, model weights from Qwen and optimizer states. A copy stays on Drive.

On the Mac, run `.venv/bin/python compare_ab.py` in the project directory. The default input is `~/Downloads/qwen17-ab.zip`. The comparison is written to `results/qwen17-ab/comparison.md`.""",
    )
    add(
        "code",
        """result = work / "qwen17-ab.zip"
run(python, "-c", "from compare_ab import export_runs; from pathlib import Path; import sys; export_runs(Path(sys.argv[1]), Path(sys.argv[2]))", str(root), str(result))
shutil.copyfile(result, root / result.name)
print(root / result.name)
if via_cli:
    # Keep the base64 encoded requests small enough for the Colab proxy.
    size = (result.stat().st_size + 7) // 8
    with result.open("rb") as stream:
        for i in range(8):
            (transfer / f"qwen17-ab.{i}").write_bytes(stream.read(size))
else:
    files.download(str(result))
""",
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    }
    path = output / "train_ab.ipynb"
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(path, archive, checksum)
    return path, archive


if __name__ == "__main__":
    build()
