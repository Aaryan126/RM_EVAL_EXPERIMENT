"""Freeze the K and L comparison and package only the inputs used on SoC."""

import json
import re
from collections import Counter
from itertools import batched
from random import Random

from audit_mix import rows
from audit_scale import CACHE, SEED, TARGETS, choose, verify_sources
from build_phase4b import DATA, FILES, package
from build_pilot import apply_lengths, load_tokenizer, verify
from prepare import ROOT, digest

SCALE = ROOT / "data/scale"
UPLOAD = tuple(f for f in FILES if not f.startswith(("data/phase4b/", "soc/"))) + (
    "data/scale/K.jsonl",
    "data/scale/L.jsonl",
    "data/scale/report.json",
    "soc/scale.sbatch",
)
MISSING = re.compile(
    r"!\[[^\]]*\]\(|<image>|<img\b|\b(?:diagram|image|figure|graph) (?:above|below|shown)\b", re.IGNORECASE
)
MARKER = re.compile(r"\[\|(?:assistant|user|system)\|\]", re.IGNORECASE)


def usable(row):
    return not MISSING.search(row["prompt"]) and not any(
        MARKER.search(x) for x in (row["prompt"], *row["chosen"], *row["rejected"])
    )


def additions():
    audit = json.loads((CACHE / "report.json").read_text())
    path = CACHE / "eligible.jsonl"
    if digest(path) != audit["eligible_sha256"]:
        raise ValueError("Changed audit pool")
    with path.open() as stream:
        pool = list(map(json.loads, stream))
    Random(SEED).shuffle(pool)
    if [r["prompt_id"] for r in choose(pool, TARGETS)] != audit["addition_ids"]:
        raise ValueError("Cannot reproduce the proposed additions")
    selected = choose(filter(usable, pool), TARGETS)
    old = set(audit["addition_ids"])
    print("Replacements", Counter(r["category"] for r in selected if r["prompt_id"] not in old))
    verify_sources(selected)
    tokenizer = load_tokenizer()
    for batch in batched(selected, 64):
        previous = [r["tokens"] for r in batch]
        apply_lengths(tokenizer, batch)
        for r, tokens in zip(batch, previous, strict=True):
            if r.pop("collapsed") or r["tokens"] != tokens:
                raise ValueError(f"Changed encoding {r['origin']}")
            r["pool"] = r["category"]
    return selected


def build():
    report = json.loads((DATA / "report.json").read_text())
    for name, sha in [
        ("pilot/train", report["pilot"]),
        ("pilot/validation", report["validation"]["sha256"]),
        ("human-v1/pairs", report["human-v1"]),
        ("ties-v1/pairs", report["ties-v1"]),
    ]:
        if digest(ROOT / f"data/{name}.jsonl") != sha:
            raise ValueError(f"Changed {name}")
    pilot = list(rows("pilot/train.jsonl"))
    extra = additions()
    if len(pilot) != 17900 or len(extra) != 17900:
        raise ValueError("Expected 17,900 pilot rows and 17,900 new rows")
    verify({"train": pilot + extra, "validation": list(rows("pilot/validation.jsonl"))})
    SCALE.mkdir(mode=0o700, exist_ok=True)
    base = (ROOT / "data/pilot/train.jsonl").read_bytes()
    report["code"] = {name: digest(ROOT / name) for name in report["code"]}
    report["audit"] = digest(CACHE / "report.json")
    for arm, group, epochs in [("K", pilot + extra, 1), ("L", pilot, 2)]:
        path = SCALE / f"{arm}.jsonl"
        with path.open("wb") as stream:
            stream.write(base)
            if arm == "K":
                for row in extra:
                    stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        report[arm] = {
            "sha256": digest(path),
            "prompts": len(group),
            "epochs": epochs,
            "tokens": epochs * sum(sum(r["tokens"]) for r in group),
            "sources": Counter(r["source"] for r in group),
        }
        print(arm, report[arm])
    if abs(report["K"]["tokens"] / report["L"]["tokens"] - 1) > 0.01:
        raise ValueError("Training budgets differ by more than 1%")
    (SCALE / "report.json").write_text(json.dumps(report, indent=2))
    package(UPLOAD, ROOT / "outputs/soc/scale.tar.gz")


if __name__ == "__main__":
    build()
