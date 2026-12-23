"""Compare K and A on matched seeds and prompts."""

import json
from zipfile import ZipFile

import numpy as np

from compare_human import SEEDS, interval
from compare_phase4b import RESULTS, load_seed
from prepare import ROOT
from review_scale import position_checks

ARMS = "AK"


def report(labels, gaps, scores, checks):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    raw = np.asarray([[scores[s][arm] for arm in ARMS] for s in SEEDS])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    lines = [
        "# Data scaling across three seeds",
        "",
        "Each seed shows A / K. The primary comparison is K minus A on all human pairs.",
        "Equal scores count as misses. Differences are in percentage points.",
        "95% intervals use 10,000 paired prompt draws within winner direction.",
        "Training seeds stay fixed. Secondary measures are exploratory.",
        "",
        "| Human pairs | N | 42 | 43 | 44 | Mean A | Mean K | K − A (95%) | 43–44 only (95%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for name, mask in {
        "Overall": gaps >= 0,
        "Under 50": gaps < 50,
        "Shorter winner": direction == "shorter",
        "Longer winner": direction == "longer",
    }.items():
        values = wins[:, :, mask]
        cells = summary(values.mean(axis=2))
        delta = values[:, 1] - values[:, 0]
        for subset in (delta, delta[1:]):
            paired = subset.mean(axis=0)
            lo, hi = interval(paired, direction[mask], rng)
            cells.append(f"{paired.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Validation | 42 | 43 | 44 | Mean A | Mean K | K − A |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in checks[42]["A"]:
        values = np.array([[checks[s][arm][name] for arm in ARMS] for s in SEEDS])
        a, k = values.mean(axis=0)
        cells = summary(values) + [f"{k - a:+.2f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def summary(values):
    by_seed = [" / ".join(f"{x:.2f}" for x in row) for row in values]
    return by_seed + [f"{x:.2f}" for x in values.mean(axis=0)]


def compare(folder=RESULTS):
    scores, checks = {}, {}
    with (ROOT / "data/pilot/validation.jsonl").open() as stream:
        prices = [r for r in map(json.loads, stream) if r["subset"] == "prices"]
    for seed in SEEDS:
        labels, scores[seed], gaps, checks[seed] = load_seed(folder, seed, ARMS)
        # load_seed has already verified these archives against the frozen validation set.
        for arm in ARMS:
            if arm == "A":
                name = "qwen17-ab" if seed == 42 else "ranks-43-44"
            else:
                name = "scale-K" if seed == 42 else f"repeat-K-{seed}"
            prefix = f"{seed}/" if seed != 42 and arm == "A" else ""
            with ZipFile(folder / f"{name}.zip") as archive:
                lines = archive.read(f"{prefix}{arm}/scores.jsonl").splitlines()
            checks[seed][arm].update(
                position_checks(prices, {r["id"]: r for r in map(json.loads, lines)})
            )
    text = report(labels, gaps, scores, checks)
    (folder / "repeat-K.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
