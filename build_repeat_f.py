"""Package code only. Check the existing cluster inputs before starting either seed."""
import io
import json
import tarfile
from zipfile import ZipFile

from evaluate_phase1 import read_cases
from evaluate_ties import RUNS
from prepare import ROOT, digest

FILES = ("assets.json", "prepare.py", "train_ab.py", "smoke.py", "ranking.py", "compare_ab.py",
         "evaluate_ties.py", "evaluate_phase1.py", "evaluate_phase2.py", "soc/repeat_f.sbatch")
DATA = ("data/phase2/FG.jsonl", "data/phase2/report.json", "data/phase2/holdout.jsonl",
        "data/pilot/validation.jsonl", "data/ties-v1/pairs.jsonl", "data/ties-v1/manifest.json",
        "data/phase1/manifest.json", "data/phase1/cases.jsonl")


def build():
    hashes = {name: digest(ROOT / name) for name in FILES + DATA}
    with ZipFile(ROOT / "results/soc/phase2-FG.zip") as archive:
        config = json.loads(archive.read("F/metrics.json"))["config"]
    required = {**config["code"], "data/phase2/FG.jsonl": config["train_sha256"],
                "data/pilot/validation.jsonl": config["validation_sha256"]}
    for name, expected in required.items():
        if hashes[name] != expected:
            raise ValueError(f"Changed from seed 42: {name}")
    _, meta = read_cases()
    for key in ("43-A", "44-A"):
        for name, sha in meta["adapters"][key].items():
            hashes[f"{RUNS[key]}/{name}"] = sha
    manifest = "".join(f"{sha}  {name}\n" for name, sha in hashes.items()).encode()
    path = ROOT / "outputs/soc/repeat-f.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name in FILES:
            archive.add(ROOT / name, arcname=name)
        info = tarfile.TarInfo("inputs.sha256")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    print(path, digest(path))


if __name__ == "__main__":
    build()
