"""Compare gap selection at the same training budget with matched seeds."""

import numpy as np

from compare_human import SEEDS, interval
from compare_phase4b import RESULTS, load_seed


def report(labels, gaps, scores, checks):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    raw = np.asarray([[scores[s][arm] for arm in "IJ"] for s in SEEDS])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    lines = [
        "# I versus J · length gap selection",
        "",
        "Cells show I → J in percent. Differences are I minus J in points.",
        "The primary group has fewer than 50 tokens between answers. Equal scores count as misses.",
        "95% intervals resample prompts 10,000 times within winner direction with all three seeds fixed.",
        "The same validation prompts informed the design. Treat this as exploratory.",
        "",
        "| Human pairs | N | 42 | 43 | 44 | Mean I | Mean J | I − J (95%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for name, mask in {
        "Under 50": gaps < 50,
        "Overall": gaps >= 0,
        "50–149": (gaps >= 50) & (gaps < 150),
        "150+": gaps >= 150,
        "Under 50, shorter": (gaps < 50) & (direction == "shorter"),
        "Under 50, longer": (gaps < 50) & (direction == "longer"),
    }.items():
        values = wins[:, :, mask]
        cells = [f"{i:.2f} → {j:.2f}" for i, j in values.mean(axis=-1)]
        delta = (values[:, 0] - values[:, 1]).mean(axis=0)
        lo, hi = interval(delta, direction[mask], rng)
        i, j = values.mean(axis=(0, 2))
        cells += [f"{i:.2f}", f"{j:.2f}", f"{delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"]
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Validation | 42 | 43 | 44 | Mean A | Mean I | Mean J | I − J |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in checks[42]["I"]:
        values = np.array([[checks[s][arm][name] for arm in "AIJ"] for s in SEEDS])
        cells = [f"{i:.2f} → {j:.2f}" for _, i, j in values]
        a, i, j = values.mean(axis=0)
        cells += [f"{a:.2f}", f"{i:.2f}", f"{j:.2f}", f"{i - j:+.2f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare(folder=RESULTS):
    scores, checks = {}, {}
    for seed in SEEDS:
        labels, scores[seed], gaps, checks[seed] = load_seed(folder, seed, "AIJ")
    text = report(labels, gaps, scores, checks)
    (folder / "phase-J.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
