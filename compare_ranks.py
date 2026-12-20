"""Compare the three matched seeds on validation prompts only."""
import json
from zipfile import ZipFile

import numpy as np

from compare_ab import ROOT, read_arm
from compare_ac import outcomes, verify
from prepare import digest
from train_ab import check_reference

SEEDS = (42, 43, 44)
FOLDER = ROOT / "results/soc"


def summarize(pairs):
    """Resample prompts with all their seeds together via the histogram of net wins."""
    ids = list(pairs[0][0])
    if not ids or any(set(ids) != scores.keys() for pair in pairs for scores in pair):
        raise ValueError("Expected identical nonempty prompt sets")
    diff = np.array([[int(c[k]) - int(a[k]) for k in ids] for a, c in pairs])
    values, counts = np.unique(diff.sum(axis=0), return_counts=True)
    draws = np.random.default_rng(42).multinomial(len(ids), counts / len(ids), size=100_000)
    interval = np.percentile((draws @ values) * 100 / diff.size, [2.5, 97.5])
    rates = np.array([[sum(scores.values()) for scores in pair] for pair in pairs]) * 100 / len(ids)
    return rates, diff.mean(axis=1) * 100, interval


def study():
    pilot = ROOT / "data/pilot"
    hashes = {key: digest(pilot / f"{key}.jsonl") for key in ("train", "validation")}
    with (pilot / "validation.jsonl").open() as stream:
        expected = {r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
                    for r in map(json.loads, stream)}
    if len(expected) != 2100:
        raise ValueError("Unexpected validation split")
    scores = {}
    checked = set()
    losses = []
    for seed in SEEDS:
        for arm, rank, original in (("A", 16, "qwen17-ab.zip"), ("C", 64, "qwen17-c.zip")):
            path = FOLDER / (original if seed == 42 else "ranks-43-44.zip")
            if path not in checked:
                if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
                    raise ValueError(f"Checksum mismatch for {path}")
                checked.add(path)
            with ZipFile(path) as bundle:
                prefix = "" if seed == 42 else f"{seed}/"
                _, _, files = read_arm(bundle, arm, expected, hashes, prefix)
            report = json.loads(files["metrics.json"])
            config = report["config"]
            if config["seed"] != seed or config["trainable"] != 2048 + rank * 1_089_536:
                raise ValueError(f"Wrong seed or size for {seed}/{arm}")
            if arm == "A":
                reference = report
            else:
                check_reference(config, reference)
            losses.append((seed, rank, *verify(files, rank)))
            scores[seed, arm] = outcomes(map(json.loads, files["scores.jsonl"].splitlines()))
            del files

    lines = ["# Validation across three seeds", "",
             "Rates are percentages. Differences are rank 64 minus rank 16 in percentage points.",
             "The 95% intervals use 100,000 prompt resamples. Each prompt keeps all three seeds.",
             "These intervals exclude training seed uncertainty. Pool comparisons are exploratory.", "",
             "| Measure | Rank 16 | Rank 64 | Difference | 95% interval | Δ42 | Δ43 | Δ44 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    details = []
    for key in scores[42, "A"]:
        pairs = [(scores[s, "A"][key], scores[s, "C"][key]) for s in SEEDS]
        rates, diff, (lo, hi) = summarize(pairs)
        a, c = rates.mean(axis=0)
        changes = " | ".join(f"{d:+.2f}" for d in diff)
        lines.append(f"| {key} | {a:.2f} | {c:.2f} | {diff.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {changes} |")
        for seed, (left, right) in zip(SEEDS, pairs, strict=True):
            details.append(f"| {key} | {seed} | {sum(left.values())}/{len(left)} | {sum(right.values())}/{len(right)} |")
    lines += ["", "| Seed | Rank | First 100 loss | Last 100 loss | Mean loss |",
              "| --- | --- | ---: | ---: | ---: |"]
    for seed, rank, first, last, avg in losses:
        lines.append(f"| {seed} | {rank} | {first:.4f} | {last:.4f} | {avg:.4f} |")
    lines += ["", "| Measure | Seed | Rank 16 | Rank 64 |", "| --- | --- | ---: | ---: |", *details]
    target = FOLDER / "comparison/ranks-all.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    print(target)


if __name__ == "__main__":
    study()
