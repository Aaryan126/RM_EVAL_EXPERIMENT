"""Check the seed 42 rank study and compute paired validation differences."""

import json
from statistics import mean
from zipfile import ZipFile

import numpy as np
from safetensors.numpy import load

from compare_ab import ROOT, read_arm
from prepare import digest
from train_ab import TARGETS, check_reference


def paired(a, c):
    """Bootstrap the three possible paired differences, keeping each prompt intact."""
    if not a or a.keys() != c.keys():
        raise ValueError("Missing or unmatched prompts")
    diff = [int(c[key]) - int(a[key]) for key in a]
    counts = np.array([diff.count(v) for v in (-1, 0, 1)])
    n = len(diff)
    draws = np.random.default_rng(42).multinomial(n, counts / n, size=100_000)
    lo, hi = np.percentile((draws[:, 2] - draws[:, 0]) * 100 / n, [2.5, 97.5])
    return (f"{sum(a.values())}/{n} | {sum(c.values())}/{n} | {100 * mean(diff):+.2f} | "
            f"{counts[0]} | {counts[2]} | [{lo:+.2f}, {hi:+.2f}]")


def outcomes(rows):
    groups = {"All pairs": {}, "All valid above wrong": {}, "Gap above spread": {}}
    for row in rows:
        good, bad = row["chosen"], row["rejected"]
        key = row["id"]
        gap = min(good) - max(bad)
        if len(good) == 1:
            groups["All pairs"][key] = gap > 0
            groups.setdefault(row["pool"], {})[key] = gap > 0
        else:
            groups["All valid above wrong"][key] = gap > 0
            groups["Gap above spread"][key] = gap > max(good) - min(good)
    return groups


def verify(files, rank):
    adapter = json.loads(files["adapter_config.json"])
    if (adapter["r"], adapter["lora_alpha"], adapter["lora_dropout"]) != (rank, 2 * rank, 0.05):
        raise ValueError("Wrong adapter settings")
    if set(adapter["target_modules"]) != set(TARGETS):
        raise ValueError("Wrong projections")
    weights = load(files["adapter_model.safetensors"])
    heads = [v.shape for k, v in weights.items() if k.endswith("score.weight")]
    if heads != [(1, 2048)] or not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Invalid weights or reward head")
    if sum(v.size for v in weights.values()) != 2048 + rank * 1_089_536:
        raise ValueError("Unexpected parameter count")
    losses = json.loads(files["loss.json"])
    if len(losses) != 560 or not np.isfinite(losses).all():
        raise ValueError("Incomplete or invalid loss history")
    return [mean(part) for part in (losses[:100], losses[-100:], losses)]


def compare():
    pilot = ROOT / "data/pilot"
    folder = ROOT / "results/soc"
    hashes = {k: digest(pilot / f"{k}.jsonl") for k in ("train", "validation")}
    with (pilot / "validation.jsonl").open() as stream:
        expected = {r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
                    for r in map(json.loads, stream)}
    outcomes_by_arm = {}
    losses = {}
    for arm, filename, rank in (("A", "qwen17-ab.zip", 16), ("C", "qwen17-c.zip", 64)):
        archive = folder / filename
        if digest(archive) != archive.with_suffix(".zip.sha256").read_text().split()[0]:
            raise ValueError(f"Bad checksum for {filename}")
        with ZipFile(archive) as bundle:
            _, _, files = read_arm(bundle, arm, expected, hashes)
        losses[arm] = verify(files, rank)
        report = json.loads(files["metrics.json"])
        if report["config"]["seed"] != 42:
            raise ValueError("Expected seed 42")
        if arm == "A":
            reference = report
        else:
            check_reference(report["config"], reference)
        outcomes_by_arm[arm] = outcomes(map(json.loads, files["scores.jsonl"].splitlines()))
    a, c = outcomes_by_arm["A"], outcomes_by_arm["C"]
    lines = ["# A and C on the same validation prompts", "",
             "Seed 42. Differences are in percentage points. Intervals use 100,000 paired prompt resamples.",
             "Pool intervals are exploratory. These estimates exclude variation across training seeds.", "",
             "| Measure | A | C | C minus A | A only | C only | 95% interval |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in a:
        lines.append(f"| {key} | {paired(a[key], c[key])} |")
    lines += ["", "| Mean training loss | A | C |", "| --- | ---: | ---: |"]
    for i, label in enumerate(("First 100 updates", "Last 100 updates", "All 560 updates")):
        lines.append(f"| {label} | {losses['A'][i]:.4f} | {losses['C'][i]:.4f} |")
    output = folder / "comparison"
    (output / "C").mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (output / "C" / name).write_bytes(content)
    text = "\n".join(lines) + "\n"
    (output / "rank-study.md").write_text(text)
    return text


if __name__ == "__main__":
    print(compare())
