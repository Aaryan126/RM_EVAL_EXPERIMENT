"""Freeze matched seed-42 splits and package only the files needed on SoC."""

import gzip
import json
import tarfile

from audit_mix import rows
from audit_phase4b import OUT, distances, strata
from build_pilot import verify
from prepare import ASSETS, ROOT, digest

DATA = ROOT / "data/phase4b"
FILES = (
    "assets.json",
    "prepare.py",
    "smoke.py",
    "ranking.py",
    "train_ab.py",
    "compare_ab.py",
    "evaluate_ties.py",
    "evaluate_human.py",
    "evaluate_phase4b.py",
    "soc/phase4b.sbatch",
    "data/pilot/validation.jsonl",
    "data/human-v1/pairs.jsonl",
    "data/human-v1/manifest.json",
    "data/ties-v1/pairs.jsonl",
    "data/ties-v1/manifest.json",
    "data/phase4b/H.jsonl",
    "data/phase4b/I.jsonl",
    "data/phase4b/report.json",
)


def check_matches(h, i):
    for n, (a, b) in enumerate(zip(h, i, strict=True)):
        total, gap = distances(a, b)
        if (
            a["source"] != "helpsteer3"
            or b["source"] != "tulu"
            or strata(a) != strata(b)
            or total > 0.1 * sum(a["tokens"])
            or gap > 30
        ):
            raise ValueError(f"Changed match at row {n}")


def prepare():
    audit = json.loads((OUT / "report.json").read_text())
    pilot = ROOT / "data/pilot"
    original = json.loads((pilot / "report.json").read_text())
    for name in ("train", "validation"):
        path = pilot / f"{name}.jsonl"
        if (
            digest(path) != audit["screened"][f"pilot/{name}.jsonl"]
            or digest(path) != original[name]["sha256"]
        ):
            raise ValueError(f"Changed pilot {name}")
    extra = {}
    for arm in "HI":
        path = OUT / f"{arm}.jsonl"
        if digest(path) != audit[arm]["sha256"]:
            raise ValueError(f"Changed additions for {arm}")
        extra[arm] = list(map(json.loads, path.read_text().splitlines()))
        if len(extra[arm]) != 600:
            raise ValueError(f"Expected 600 additions for {arm}")
    check_matches(extra["H"], extra["I"])
    base = list(rows("pilot/train.jsonl"))
    if len(base) != 17900:
        raise ValueError("Unexpected pilot size")
    verify(
        {
            "train": base + extra["H"] + extra["I"],
            "validation": list(rows("pilot/validation.jsonl")),
        }
    )
    report = {
        "validation": original["validation"],
        "tokenizer_revision": ASSETS["1.7B"]["revision"],
        "pilot": original["train"]["sha256"],
        "audit": digest(OUT / "report.json"),
        "code": {name: digest(ROOT / name) for name in ("train_ab.py", "ranking.py", "smoke.py")},
    }
    for suite in ("human-v1", "ties-v1"):
        folder = ROOT / "data" / suite
        sha = digest(folder / "pairs.jsonl")
        if sha != json.loads((folder / "manifest.json").read_text())["sha256"]:
            raise ValueError(f"Changed {suite}")
        report[suite] = sha
    DATA.mkdir(mode=0o700, exist_ok=True)
    for arm, additions in extra.items():
        # The trainer shuffles row indices with one seed, then sorts within each update.
        path = DATA / f"{arm}.jsonl"
        with path.open("wb") as stream:
            stream.write((pilot / "train.jsonl").read_bytes())
            for row in additions:
                row["pool"] = f"addition_{arm}"
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        report[arm] = {"prompts": 18500, "sha256": digest(path), "additions": audit[arm]["sha256"]}
    (DATA / "report.json").write_text(json.dumps(report, indent=2))


def package(files, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".part")
    with (
        gzip.GzipFile(str(temp), "wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as archive,
    ):
        for name in files:
            path = ROOT / name
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mode = 0o600
            with path.open("rb") as f:
                archive.addfile(info, f)
    temp.replace(output)
    print(output, digest(output))


def build():
    prepare()
    package(FILES, ROOT / "outputs/soc/phase4b.tar.gz")


if __name__ == "__main__":
    build()
