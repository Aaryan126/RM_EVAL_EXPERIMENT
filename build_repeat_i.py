"""Reuse the seed-42 I data, training code and validation suites without rebuilding splits."""

import json

from build_phase4b import DATA, FILES, package
from compare_phase4b import RESULTS, checked
from evaluate_phase4b import validate
from prepare import ROOT, digest

UPLOAD = tuple(f for f in FILES if f not in ("data/phase4b/H.jsonl", "soc/phase4b.sbatch")) + (
    "soc/repeat_i.sbatch",
)


def build():
    report = json.loads((DATA / "report.json").read_text())
    with checked(RESULTS / "phase4b-I.zip") as archive:
        info = json.loads(archive.read("I/metrics.json"))
        checks = json.loads(archive.read("I/checks.json"))
    validate(checks, "I", report, info)
    expected = {
        **report["code"],
        "data/phase4b/I.jsonl": report["I"]["sha256"],
        "data/pilot/validation.jsonl": report["validation"]["sha256"],
        "data/human-v1/pairs.jsonl": report["human-v1"],
        "data/ties-v1/pairs.jsonl": report["ties-v1"],
    }
    for name, sha in expected.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed since I1: {name}")
    package(UPLOAD, ROOT / "outputs/soc/repeat-i.tar.gz")


if __name__ == "__main__":
    build()
