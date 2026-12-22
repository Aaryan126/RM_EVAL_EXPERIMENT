"""Compare I with A on the same prompts and seeds. Keep the two repeats distinct."""

import numpy as np

from compare_human import SEEDS, interval
from compare_phase4b import RESULTS, load_seed


def report(labels, gaps, scores, checks):
    gold = np.array([row["winner"] for row in labels])
    direction = np.array([row["direction"] for row in labels])
    raw = np.asarray([[scores[s][arm] for arm in "AI"] for s in SEEDS])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    masks = {
        "Overall": np.ones(len(labels), bool),
        "Under 50": gaps < 50,
        "50–149": (gaps >= 50) & (gaps < 150),
        "150+": gaps >= 150,
        "Under 50, shorter winner": (gaps < 50) & (direction == "shorter"),
        "Under 50, longer winner": (gaps < 50) & (direction == "longer"),
    }
    lines = [
        "# I versus A · matched seeds",
        "",
        "Each seed shows A → I in percent. Differences are I minus A in points.",
        "Seed 42 prompted this check. Use seeds 43 and 44 to assess replication.",
        "95% intervals resample prompts 10,000 times within winner direction, holding seeds fixed.",
        "A trained for 560 updates and I for 579. Tied scores count as misses.",
        "",
        "| Human pairs | N | 42 | 43 | 44 | Repeat difference (95%) | All three difference (95%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for name, mask in masks.items():
        values = wins[:, :, mask]
        cells = [f"{a:.2f} → {i:.2f}" for a, i in values.mean(axis=2)]
        for group in (values[1:], values):
            delta = (group[:, 1] - group[:, 0]).mean(axis=0)
            lo, hi = interval(delta, direction[mask], rng)
            cells.append(f"{delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Validation | 42 | 43 | 44 | Repeat difference | All three difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in checks[42]["A"]:
        values = np.array([[checks[s][arm][key] for arm in "AI"] for s in SEEDS])
        cells = [f"{a:.2f} → {i:.2f}" for a, i in values]
        delta = values[:, 1] - values[:, 0]
        cells += [f"{delta[1:].mean():+.2f}", f"{delta.mean():+.2f}"]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare(folder=RESULTS):
    scores, checks = {}, {}
    for seed in SEEDS:
        labels, scores[seed], gaps, checks[seed] = load_seed(folder, seed, "AI")
    text = report(labels, gaps, scores, checks)
    (folder / "repeat-I.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
