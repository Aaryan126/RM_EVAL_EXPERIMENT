"""Compute the Ai2 Ties formula on independent data, then compare matched seeds."""
import json
from zipfile import ZipFile

import numpy as np

from evaluate_ties import DATA, RUNS, read_suite
from prepare import ROOT, digest

LABELS = ("Composite", "Tied accuracy", "Reference accuracy", "Gap above spread", "Hard margin")


def components(cases, scores):
    """Use the same six answers in both halves, with different correctness masks."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(cases), 2, 6) or not np.isfinite(scores).all():
        raise ValueError("Expected six finite scores on both questions for each pair")
    mask = np.array([[[x in row["valid"] for x in row["options"]],
                      [x == row["answer"] for x in row["options"]]] for row in cases])
    if not (mask.sum(axis=2) == [3, 1]).all() or (mask[:, 1] & ~mask[:, 0]).any():
        raise ValueError("Invalid Ties labels")
    floor = np.where(mask, scores, np.inf).min(axis=2)
    gap, ref = (floor - np.where(mask, -np.inf, scores).max(axis=2)).T
    spread = np.where(mask[:, 0], scores[:, 0], -np.inf).max(axis=1) - floor[:, 0]
    hard = np.minimum(gap, ref)
    # The official adjustment excludes zero spreads from both numerator and count.
    eligible = spread > 0
    bonus = np.zeros_like(gap)
    bonus[eligible] = np.tanh(hard[eligible] / spread[eligible] - 1)
    return np.column_stack((gap > 0, ref > 0, gap > spread, hard > spread, bonus, eligible))


def summarize(values):
    """Combine per-pair means on the last axis. Preserve any model and seed axes."""
    means = values.mean(axis=-2)
    rates = means[..., :4]
    bonus = np.divide(means[..., 4], means[..., 5], out=np.zeros_like(means[..., 4]),
                      where=means[..., 5] > 0)
    score = rates @ [30, 30, 20, 20] + bonus
    return np.concatenate([score[..., None], 100 * rates], axis=-1)


def intervals(values, repeats=10000):
    """Resample each question pair once across all six runs, within each family."""
    rng = np.random.default_rng(42)
    diffs = []
    for start in range(0, repeats, 50):
        size = min(50, repeats - start)
        # Rows are grouped by family, with 200 consecutive pairs per family.
        idx = rng.integers(200, size=(size, 10, 200)) + np.arange(10)[None, :, None] * 200
        draw = summarize(values[:, :, idx.reshape(size, -1), :]).mean(axis=0)
        diffs.append(draw[1] - draw[0])
    return np.percentile(np.concatenate(diffs), [2.5, 97.5], axis=0)


def report(cases, data):
    pools = [row["pool"] for row in cases]
    families = list(dict.fromkeys(pools))
    if len(families) != 10 or pools != [name for name in families for _ in range(200)]:
        raise ValueError("Expected ten contiguous families of 200 pairs")
    values = np.array([[components(cases, data[f"{seed}-{arm}"]) for arm in "AC"]
                       for seed in (42, 43, 44)])
    by_seed = summarize(values)
    lo, hi = intervals(values)
    lines = ["# Independent Ties validation v1", "",
             "Scores use the Ai2 formula on our own questions. Differences are rank 64 minus rank 16.",
             "95% intervals use 10,000 paired resamples within families and hold training seeds fixed.", "",
             "| Measure | Rank 16 | Rank 64 | Difference | 95% interval |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for i, label in enumerate(LABELS):
        a, c = by_seed.mean(axis=0)[:, i]
        lines.append(f"| {label} | {a:.2f} | {c:.2f} | {c-a:+.2f} | [{lo[i]:+.2f}, {hi[i]:+.2f}] |")
    lines += ["", "| Composite | Rank 16 | Rank 64 | Difference |", "| --- | ---: | ---: | ---: |"]
    for i, seed in enumerate((42, 43, 44)):
        a, c = by_seed[i, :, 0]
        lines.append(f"| Seed {seed} | {a:.2f} | {c:.2f} | {c-a:+.2f} |")
    for i, name in enumerate(families):
        a, c = summarize(values[:, :, i*200:(i+1)*200, :]).mean(axis=0)[:, 0]
        lines.append(f"| {name} | {a:.2f} | {c:.2f} | {c-a:+.2f} |")
    return "\n".join(lines) + "\n"


def compare(folder=ROOT / "results/soc"):
    path = folder / "ties-v1.zip"
    if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError(f"Checksum mismatch: {path}")
    cases = read_suite()
    locks = json.loads((DATA / "adapters.json").read_text())
    data = {}
    with ZipFile(path) as archive:
        for key in RUNS:
            payload = json.loads(archive.read(f"{key}.json"))
            if (payload["run"] != key or payload["adapter"] != locks[key]
                    or payload["suite"] != digest(DATA / "pairs.jsonl")):
                raise ValueError(f"{key}: unexpected model or data")
            data[key] = payload["scores"]
    text = report(cases, data)
    (folder / "ties-v1.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
