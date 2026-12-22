"""Compare score ordering at each distance from the budget on held-out price menus."""

import json
import re

import numpy as np

from compare_ab import read_arm
from compare_human import SEEDS, interval
from compare_phase4b import DATA, RESULTS, checked
from prepare import ROOT, digest

OFFSETS = (-3, -1, 0, 1, 2, 4)


def ordered(row, scores):
    budget = int(re.search(r"at most \$(\d+)", row["prompt"])[1])
    offsets = {
        name: int(price) - budget for name, price in re.findall(r"(\w+) \$(\d+)", row["prompt"])
    }
    values = {}
    for field in ("chosen", "rejected"):
        for name, score in zip(row[field], scores[field], strict=True):
            offset = offsets[name]
            if (offset <= 0) != (field == "chosen"):
                raise ValueError("Incorrect price label")
            values[offset] = score
    if sorted(values) != list(OFFSETS):
        raise ValueError("Missing price offset")
    return [values[d] for d in OFFSETS]


def collect():
    path = ROOT / "data/pilot/validation.jsonl"
    report = json.loads((DATA / "report.json").read_text())
    if digest(path) != report["validation"]["sha256"]:
        raise ValueError("Changed pilot validation")
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    expected = {r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"])) for r in rows}
    prices = [r for r in rows if r["subset"] == "prices"]
    out = []
    for seed in SEEDS:
        pair = []
        for arm in "AI":
            if arm == "A":
                name = "qwen17-ab" if seed == 42 else "ranks-43-44"
            else:
                name = "phase4b-I" if seed == 42 else f"repeat-I-{seed}"
            prefix = f"{seed}/" if arm == "A" and seed != 42 else ""
            hashes = {
                "train": report["pilot"] if arm == "A" else report["I"]["sha256"],
                "validation": digest(path),
            }
            with checked(RESULTS / f"{name}.zip") as archive:
                cfg, _, files = read_arm(archive, arm, expected, hashes, prefix)
            if cfg["seed"] != seed:
                raise ValueError(f"Wrong seed in {name}")
            scores = {r["id"]: r for r in map(json.loads, files["scores.jsonl"].splitlines())}
            pair.append([ordered(r, scores[r["prompt_id"]]) for r in prices])
        out.append(pair)
    return prices, np.array(out)


def review():
    prices, raw = collect()
    wins = raw[..., :3, None] > raw[..., None, 3:]
    strict = wins.all(axis=(-1, -2))
    losses = strict[:, 0] & ~strict[:, 1]
    gains = strict[:, 1] & ~strict[:, 0]
    print("A only / I only by seed", losses.sum(axis=1), gains.sum(axis=1))
    print("All seeds", losses.all(0).sum(), gains.all(0).sum())
    print("Two or more", (losses.sum(0) >= 2).sum(), (gains.sum(0) >= 2).sum())
    rng = np.random.default_rng(42)
    for name, test in [
        ("strict", strict),
        ("any affordable on top", raw[..., :3].max(-1) > raw[..., 3:].max(-1)),
        ("all comparisons", wins.mean((-1, -2))),
        ("exact budget", wins[..., 2, :].mean(-1)),
        ("cheaper", wins[..., :2, :].mean((-1, -2))),
        ("boundary", wins[..., 2, 0]),
    ]:
        a, i = test.mean(0) * 100
        print(name, a.mean(), i.mean(), interval(i - a, np.ones(len(prices)), rng))
    print("A and I by offset", wins.mean((0, 2)) * 100)
    for n in np.flatnonzero(losses.sum(0) >= 2):
        print(
            prices[n]["origin"],
            prices[n]["prompt"],
            "misses per seed",
            (~wins[:, 1, n]).sum((1, 2)),
        )
    print("score ties", (raw[..., :3, None] == raw[..., None, 3:]).sum((0, 2, 3, 4)))


if __name__ == "__main__":
    review()
