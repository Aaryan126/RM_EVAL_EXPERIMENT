"""Report human preference accuracy and paired differences over the same 1,000 prompts."""

import json
from zipfile import ZipFile

import numpy as np

from evaluate_human import DATA, RUNS, validate
from prepare import ROOT, digest

SEEDS = (42, 43, 44)


def load(folder, data):
    manifest = json.loads((data / "manifest.json").read_text())
    audit = json.loads((data / "audit.json").read_text())
    path = folder / "human-v1.zip"
    if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Archive checksum mismatch")
    if (
        audit["labels"] != digest(data / "labels.jsonl")
        or audit["pairs"] != manifest["sha256"]
        or digest(data / "pairs.jsonl") != manifest["sha256"]
    ):
        raise ValueError("Changed local inputs")
    labels = list(map(json.loads, (data / "labels.jsonl").read_text().splitlines()))
    if (
        len({r["prompt_id"] for r in labels}) != len(labels)
        or len(labels) != manifest["prompts"]
        or any(r["winner"] not in (0, 1) for r in labels)
    ):
        raise ValueError("Invalid or duplicated labels")
    scores = {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{key}.json" for key in RUNS):
            raise ValueError("Expected nine model outputs")
        for key in RUNS:
            record = json.loads(archive.read(f"{key}.json"))
            validate(record, key, manifest)
            scores[key] = record["scores"]
    return labels, scores


def interval(delta, directions, rng):
    # Preserve the same question and both models across all seeds in each draw.
    draws = np.zeros(10000)
    for direction in np.unique(directions):
        d = delta[directions == direction]
        values, counts = np.unique(d, return_counts=True)
        draws += rng.multinomial(len(d), counts / len(d), size=len(draws)) @ values
    return np.percentile(draws / len(delta), [2.5, 97.5])


def report(labels, scores):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    raw = np.asarray([[scores[f"{s}-{a}"] for a in "ACF"] for s in SEEDS])
    # A tied logit fails the strict preference test.
    margin = (raw[..., 0] - raw[..., 1]) * (1 - 2 * gold)
    wins = (margin > 0).astype(float) * 100
    groups = {"All": np.ones(len(gold), dtype=bool)}
    for field in ("direction", "strength", "topic"):
        values = np.array([r[field] for r in labels])
        for value in np.unique(values):
            groups[f"{field} {value}"] = values == value
    lines = [
        "# Phase 4A · HelpSteer2",
        "",
        "Strict wins in percent. Equal rewards count as misses.",
        "Differences are points with paired 95% prompt intervals. Seeds stay fixed.",
        "Only the overall measure is primary. Topic tags are keyword estimates.",
        "",
        "| Slice | Pairs | A | C | F | C − A | F − A |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for name, mask in groups.items():
        avg = wins[:, :, mask].mean(axis=0)
        cells = [f"{x:.2f}" for x in avg.mean(axis=1)]
        for result in avg[1:]:
            delta = result - avg[0]
            lo, hi = interval(delta, direction[mask], rng)
            cells.append(f"{delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")
    lines += ["", "| Seed | A | C | F | C − A | F − A |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s, (a, c, f) in zip(SEEDS, wins.mean(axis=2), strict=True):
        lines.append(f"| {s} | {a:.2f} | {c:.2f} | {f:.2f} | {c - a:+.2f} | {f - a:+.2f} |")
    return "\n".join(lines) + "\n"


def compare(folder=ROOT / "results/soc", data=DATA):
    text = report(*load(folder, data))
    (folder / "human-v1.md").write_text(text)
    return text


if __name__ == "__main__":
    print(compare())
