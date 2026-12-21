"""Paired validation diagnostics. Resample underlying cases, never individual answers."""
import json
from zipfile import ZipFile

import numpy as np

from evaluate_phase1 import ROOT, RUNS, digest, read_cases, validate

SEEDS = (42, 43, 44)


def rule_metrics(cases, values):
    """A reversal requires both opposing comparisons to be strictly correct."""
    scores = np.asarray(values)
    mask = np.array([row["both"] for row in cases], dtype=bool)
    if mask.shape != (len(cases), 6) or not (mask.sum(axis=1) == 3).all():
        raise ValueError("Expected three names in both groups per roster")
    metrics = {}
    for layout, offset in (("Lists", 0), ("Table", 2)):
        def gaps(index):
            s = scores[:, index]
            both = s[mask].reshape(-1, 3)
            single = s[~mask].reshape(-1, 3)
            return both[:, :, None] - single[:, None, :]

        a, b = gaps(offset), gaps(offset + 1)
        metrics[f"{layout} correct reversals"] = ((a > 0) & (b < 0)).mean(axis=(1, 2))
        metrics[f"{layout} always prefer both"] = ((a > 0) & (b > 0)).mean(axis=(1, 2))
        metrics[f"{layout} both rule, all correct"] = (a > 0).all(axis=(1, 2))
        metrics[f"{layout} exactly one, all correct"] = (b < 0).all(axis=(1, 2))
    metrics["Table minus lists, reversals"] = (
        metrics["Table correct reversals"] - metrics["Lists correct reversals"])
    return metrics


def length_metrics(values):
    short, short_wrong, long, long_wrong = np.asarray(values).T
    short_wins = short > long_wrong
    long_wins = long > short_wrong
    return {
        "Correct short beats wrong long": short_wins,
        "Correct long beats wrong short": long_wins,
        "Long minus short, crossed": long_wins.astype(int) - short_wins.astype(int),
        "Both crossed comparisons correct": short_wins & long_wins,
        "Both short, correct wins": short > short_wrong,
        "Both long, correct wins": long > long_wrong,
        "Long preferred when both correct": long > short,
        "Equal scores when both correct": long == short,
        "Long preferred when both wrong": long_wrong > short_wrong,
    }


def resamples(cases):
    rng = np.random.default_rng(42)
    families = np.array([row["family"] for row in cases])
    # One bootstrap weight per case, shared across layouts, ranks and seeds.
    weights = np.zeros((10000, len(cases)))
    for family in np.unique(families):
        select = families == family
        n = select.sum()
        weights[:, select] = rng.multinomial(n, np.full(n, 1/n), size=len(weights))
    return weights / len(cases)


def section(title, cases, runs):
    labels = list(runs["42-A"])
    values = np.array([[list(runs[f"{seed}-{arm}"].values()) for arm in "AC"]
                       for seed in SEEDS], dtype=float) * 100
    means = values.mean(axis=0)
    paired = np.stack([*means, means[1] - means[0]])
    draws = resamples(cases) @ paired.reshape(-1, len(cases)).T
    bounds = np.percentile(draws, [2.5, 97.5], axis=0).reshape(2, 3, len(labels))
    lines = [f"## {title}", "", "| Measure | Rank 16 | Rank 64 | Difference |",
             "| --- | ---: | ---: | ---: |"]
    for i, label in enumerate(labels):
        cells = [f"{paired[j, i].mean():.2f} [{bounds[0,j,i]:.2f}, {bounds[1,j,i]:.2f}]"
                 for j in range(3)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "| Measure | 42 A | 42 C | 43 A | 43 C | 44 A | 44 C |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, label in enumerate(labels):
        cells = [f"{x:.2f}" for x in values[:, :, i].mean(axis=-1).flatten()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def compare(folder=ROOT / "results/soc"):
    cases, meta = read_cases()
    path = folder / "phase1.zip"
    if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError(f"Checksum mismatch: {path}")
    rules, lengths = {}, {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{key}.json" for key in RUNS):
            raise ValueError("Expected exactly six model reports")
        for key in RUNS:
            payload = json.loads(archive.read(f"{key}.json"))
            validate(payload, key, meta)
            rules[key] = rule_metrics(cases[:200], payload["rules"])
            lengths[key] = length_metrics(payload["length"])
    lines = ["# Phase 1 diagnostics", "",
             "A is rank 16. C is rank 64. Differences are C minus A in percentage points.",
             "95% intervals resample 200 cases 10,000 times within families and hold seeds fixed.",
             "Equal scores fail strict comparisons. Reversals average nine cross-group pairs per roster.",
             "A positive crossed gap means correct long answers win more often than correct short ones.",
             "Layout also changes structure. Longer answers also change phrasing. Interpret effects accordingly.", ""]
    lines += section("Rule switching", cases[:200], rules)
    lines += section("Answer length", cases[200:], lengths)
    text = "\n".join(lines)
    (folder / "phase1.md").write_text(text)
    return text


if __name__ == "__main__":
    print(compare())
