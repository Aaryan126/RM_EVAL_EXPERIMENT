"""Compare the two scaling recipes and A on matched seeds and prompts."""

import numpy as np

from compare_human import SEEDS, interval
from compare_phase4b import RESULTS, load_seed

ARMS = "AKL"


def report(labels, gaps, scores, checks):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    raw = np.asarray([[scores[s][arm] for arm in ARMS] for s in SEEDS])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    lines = [
        "# Data scaling across three seeds",
        "",
        "Each seed shows A / K / L. The primary comparison is K minus L on all human pairs.",
        "Equal scores count as misses. Differences are in percentage points.",
        "95% intervals use 10,000 paired prompt draws within winner direction.",
        "Training seeds stay fixed. Secondary measures are exploratory.",
        "",
        "| Human pairs | N | 42 | 43 | 44 | Mean A | Mean K | Mean L | K − L (95%) | K − A (95%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
        for index in (2, 0):
            delta = (values[:, 1] - values[:, index]).mean(axis=0)
            lo, hi = interval(delta, direction[mask], rng)
            cells.append(f"{delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Validation | 42 | 43 | 44 | Mean A | Mean K | Mean L | K − L | K − A |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in checks[42]["A"]:
        values = np.array([[checks[s][arm][name] for arm in ARMS] for s in SEEDS])
        a, k, l_control = values.mean(axis=0)
        cells = summary(values) + [f"{k - l_control:+.2f}", f"{k - a:+.2f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def summary(values):
    by_seed = [" / ".join(f"{x:.2f}" for x in row) for row in values]
    return by_seed + [f"{x:.2f}" for x in values.mean(axis=0)]


def compare(folder=RESULTS):
    scores, checks = {}, {}
    for seed in SEEDS:
        labels, scores[seed], gaps, checks[seed] = load_seed(folder, seed, ARMS)
    text = report(labels, gaps, scores, checks)
    (folder / "scale-repeats.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
