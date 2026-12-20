"""One weight per prompt, including prompts with multiple valid answers."""

from collections import defaultdict
from statistics import mean

import torch
from torch.nn import functional as F


def objective(scores, counts, penalty):
    """Return one loss per prompt. The first column of counts is the number of valid answers."""
    losses = []
    start = 0
    for good, bad in counts:
        if min(good, bad) < 1:
            raise ValueError("A group needs both valid and invalid answers")
        positive = scores[start : start + good].float()
        start += good
        negative = scores[start : start + bad].float()
        start += bad
        loss = F.softplus(negative[None, :] - positive[:, None]).mean()
        if good > 1:
            loss = loss + penalty * positive.var(unbiased=False)
        losses.append(loss)
    if start != scores.numel():
        raise ValueError("Score count does not match answer groups")
    return torch.stack(losses)


def metrics(predictions):
    """Validation diagnostics only. Never substitute them for the official benchmark."""
    pairs = defaultdict(list)
    ties = defaultdict(list)
    for row in predictions:
        good, bad = row["chosen"], row["rejected"]
        if len(good) == 1:
            pairs[row["pool"]].append(float(good[0] > bad[0]))
        else:
            gap = min(good) - max(bad)
            spread = max(good) - min(good)
            ties["all_correct_above_wrong"].append(float(gap > 0))
            ties["gap_above_spread"].append(float(gap > spread))
            ties["mean_spread"].append(spread)
            ties["mean_gap"].append(gap)
    return {
        "pair_accuracy": mean(x for values in pairs.values() for x in values),
        "by_pool": {k: mean(v) for k, v in sorted(pairs.items())},
        "ties": {k: mean(v) for k, v in ties.items()},
    }
