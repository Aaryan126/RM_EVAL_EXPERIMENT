"""Inspect the frozen price menus and screen K additions for budget language."""

import json
import re
from collections import Counter

import numpy as np

from compare_phase4b import RESULTS, checked, load_seed
from prepare import ROOT
from review_prices import OFFSETS, ordered


def menu(row, scores):
    values = np.array(ordered(row, scores))
    names = re.findall(r"(\w+) \$\d+", row["prompt"].split("I can spend")[0])
    rewards = dict(
        zip(row["chosen"] + row["rejected"], scores["chosen"] + scores["rejected"], strict=True)
    )
    if len(names) != 6 or set(names) != set(rewards):
        raise ValueError(f"Unexpected menu in {row['origin']}")
    best = [i for i, name in enumerate(names) if rewards[name] == max(rewards.values())]
    return names[0], values, [(i, names[i], 1 / len(best)) for i in best]


def position_checks(rows, scores):
    """Split top rank credit across ties. Count a tied affordable score as a miss."""
    records = []
    for row in rows:
        first, values, best = menu(row, scores[row["prompt_id"]])
        records.append(
            (
                first in row["chosen"],
                max(values[:3]) > max(values[3:]),
                sum(weight for index, _, weight in best if index == 0),
            )
        )
    valid, success, credit = np.array(records).T
    return {
        "First item top credit": 100 * credit.mean(),
        "Affordable on top when first affordable": 100 * success[valid == 1].mean(),
        "Affordable on top when first too costly": 100 * success[valid == 0].mean(),
    }


def review():
    load_seed(RESULTS, 42, "AKL")
    with (ROOT / "data/pilot/validation.jsonl").open() as stream:
        prices = [r for r in map(json.loads, stream) if r["subset"] == "prices"]
    print("Offsets", OFFSETS)
    for arm, name in zip("AKL", ("qwen17-ab", "scale-K", "scale-L"), strict=True):
        with checked(RESULTS / f"{name}.zip") as archive:
            scores = {
                r["id"]: r
                for r in map(json.loads, archive.read(f"{arm}/scores.jsonl").splitlines())
            }
        print(arm, position_checks(prices, scores))
        counts = Counter()
        positions = np.zeros(6)
        items = Counter()
        values = []
        for row in prices:
            first, offsets, best = menu(row, scores[row["prompt_id"]])
            counts["first valid" if first in row["chosen"] else "first invalid"] += 1
            if max(offsets[:3]) <= max(offsets[3:]):
                counts["misses"] += 1
                counts["first invalid misses"] += int(first in row["rejected"])
                counts["first sole winner invalid"] += int(
                    first in row["rejected"] and len(best) == 1 and best[0][0] == 0
                )
            values.append(offsets)
            for index, item, weight in best:
                positions[index] += weight
                items[item] += weight
        print(counts)
        x = np.array(values)
        top = x[:, :3].max(1) - x[:, 3:].max(1)
        print(arm, "best by position", positions, "best by item", items)
        print("Median centered scores by price", np.median(x - x.mean(1, keepdims=True), axis=0))
        print("Top affordable minus top over budget, quartiles", np.percentile(top, [25, 50, 75]))
        print(
            "Over-budget items beating all affordable options by offset",
            (x[:, 3:] > x[:, :3].max(1, keepdims=True)).sum(0),
        )
    with (ROOT / "data/scale/K.jsonl").open() as stream:
        additions = [r for i, r in enumerate(map(json.loads, stream)) if i >= 17900]
    hits = [
        r
        for r in additions
        if re.search(
            r"\b(?:afford\w*|budget\w*|at most|no more than|under)\b", r["prompt"], re.IGNORECASE
        )
        and re.search(r"\$\s*\d", r["prompt"])
    ]
    print("Keyword hits", len(hits), "of", len(additions))
    for row in hits:
        if re.search(r"\bafford\w*\b", row["prompt"], re.IGNORECASE):
            print(row["origin"], row["prompt"][:120])


if __name__ == "__main__":
    review()
