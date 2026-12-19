"""Download pinned public assets, verify hashes and check the held-out split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
ASSETS = json.loads((ROOT / "assets.json").read_text())
SUBSETS = {"Factuality": 475, "Precise IF": 160, "Math": 183,
           "Safety": 450, "Focus": 495, "Ties": 102}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(key, offline, weights=True):
    spec = ASSETS[key]
    repo, rev = spec["repo"], spec["revision"]
    directory = ROOT / spec["directory"]
    for name, expected in spec["sha256"].items():
        if not weights and name.endswith(".safetensors"):
            continue
        path = directory / name
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch. Move aside {path} and rerun.")
            continue
        if offline:
            raise FileNotFoundError(path)
        prefix = "datasets/" if key == "benchmark" else ""
        url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}"
        if key == "evaluator":
            url = f"https://codeload.github.com/{repo}/zip/{rev}"
        print(f"Downloading {name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        subprocess.run(["curl", "-q", "-fsSL", "--retry", "3", "--proto", "=https",
                        "--output", str(part), url], check=True)
        if digest(part) != expected:
            raise ValueError(f"Bad download: {part}")
        part.replace(path)
    if key == "evaluator":
        with zipfile.ZipFile(directory / "reward-bench.zip") as archive:
            archive.extractall(directory)
    print(f"Verified {repo} @ {rev[:10]}" + ("" if weights else " (metadata and tokenizer)"))


def check_benchmark():
    folder = ROOT / ASSETS["benchmark"]["directory"]
    rows = pq.read_table(folder / "data/test-00000-of-00001.parquet").to_pylist()
    counts = Counter(r["subset"] for r in rows)
    if counts != SUBSETS or len({(r["subset"], r["id"]) for r in rows}) != len(rows):
        raise ValueError("Unexpected subset sizes or duplicate (subset, id)")
    total = 0
    for i, row in enumerate(rows):
        good, bad = len(row["chosen"]), len(row["rejected"])
        if (good, bad, good + bad) != (row["num_correct"], row["num_incorrect"],
                                        row["total_completions"]):
            raise ValueError(f"Inconsistent counts in row {i}")
        total += good + bad
    if total != 8977:
        raise ValueError(f"Unexpected completion count: {total}")
    print(f"Test only | {len(rows)} examples | {total} completions | {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["1.7B", "4B"], default="1.7B",
                        help="Only download weights for this model")
    parser.add_argument("--offline", action="store_true", help="Verify without downloading")
    args = parser.parse_args()
    fetch("benchmark", args.offline)
    check_benchmark()
    fetch("evaluator", args.offline)
    for model in ("1.7B", "4B"):
        fetch(model, args.offline, weights=model == args.model)
