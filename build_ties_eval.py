"""Pin remote files to the locally verified model exports. Upload no weights."""
import json
import tarfile
from zipfile import ZipFile

from evaluate_ties import DATA, RUNS, read_suite
from prepare import ROOT, digest, ASSETS


def build():
    read_suite()
    results = ROOT / "results/soc"
    locks = {}
    checked = set()
    for key in RUNS:
        seed, arm = key.split("-")
        filename = {"42-A": "qwen17-ab.zip", "42-C": "qwen17-c.zip"}.get(key, "ranks-43-44.zip")
        archive = results / filename
        if archive not in checked:
            if digest(archive) != archive.with_suffix(".zip.sha256").read_text().split()[0]:
                raise ValueError(f"Bad checksum for {archive}")
            checked.add(archive)
        prefix = arm if seed == "42" else f"{seed}/{arm}"
        with ZipFile(archive) as bundle:
            report = json.loads(bundle.read(f"{prefix}/metrics.json"))
        cfg = report["config"]
        if (cfg["arm"], cfg["seed"], cfg["revision"], report["updates"], report["reload_verified"]) != (
                arm, int(seed), ASSETS["1.7B"]["revision"], 560, True):
            raise ValueError(f"Unexpected run {key}")
        locks[key] = {name: report["files"][name] for name in
                      ("adapter_config.json", "adapter_model.safetensors")}
    (DATA / "adapters.json").write_text(json.dumps(locks, indent=2) + "\n")
    target = ROOT / "outputs/soc/ties-v1.tar.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as bundle:
        for name in ("assets.json", "prepare.py", "train_ab.py", "smoke.py", "ranking.py",
                     "evaluate_ties.py", "soc/ties.sbatch", "data/ties-v1/pairs.jsonl",
                     "data/ties-v1/manifest.json", "data/ties-v1/adapters.json"):
            bundle.add(ROOT / name, arcname=name)
    print(target, target.stat().st_size, digest(target))


if __name__ == "__main__":
    build()
