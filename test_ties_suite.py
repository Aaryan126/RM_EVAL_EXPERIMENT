import calendar
import re
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from compare_ties import components, summarize
from evaluate_ties import DATA, read_suite, score, verify_adapter
from test_training import toy_base
from ties_suite import generate


def solve(pool, prompt):
    """Independently classify options from the displayed text."""
    rule, choices, request = prompt.splitlines()
    choices = choices.split(": ")[1].split(" | ")
    numbers = list(map(int, re.findall(r"\d+", rule)))
    tail = rule[:-1].split()[-1]

    def correct(x):
        if pool == "factors":
            return numbers[0] % int(x) == 0
        if pool == "fractions":
            a, b = map(int, x.split("/"))
            return a * numbers[1] == b * numbers[0]
        if pool == "sorting":
            return sum((int(k) > int(x) if "largest" in rule else int(k) < int(x))
                       for k in choices) < 3
        if pool == "logic":
            return re.findall(r"\b[A-Z][a-z]+\b", rule.split("Art = ")[1]).count(x) == 1
        if pool == "dates":
            return calendar.day_name[date.fromisoformat(x).weekday()] == tail
        if pool == "units":
            n, unit = x.split()
            return int(n) == numbers[0] * {"m": 1000, "cm": 100000, "mm": 1000000}[unit]
        if pool == "geometry":
            a, b = map(int, x.split(" x "))
            return a*b == numbers[0]
        if pool == "strings":
            return x in [tail[i:i+3] for i in range(len(tail)-2)]
        if pool == "ordering":
            letters, a, b = re.search(r"of (\w+) with (.) before (.)", rule).groups()
            return sorted(letters) == sorted(x) and a in x.split(b)[0]
        if pool == "table":
            cost, stock = re.search(rf"\b{x} (\d+) (\d+)", rule).groups()
            return int(cost) <= numbers[0] and int(stock) >= numbers[1]
        raise ValueError(pool)

    good = [x for x in choices if correct(x)]
    if "any one" in request:
        return good
    index = next(i for i, name in enumerate(("first", "second", "last")) if name in request)
    return [good[index]]


class TiesTests(unittest.TestCase):
    def test_labels(self):
        for case in generate([], per_family=6):
            self.assertEqual(solve(case["pool"], case["tied"]), case["valid"])
            self.assertEqual(solve(case["pool"], case["ref"]), [case["answer"]])

    @unittest.skipUnless((DATA / "pairs.jsonl").exists(), "Build the frozen suite first")
    def test_frozen_labels(self):
        for i, case in enumerate(read_suite()):
            self.assertEqual(solve(case["pool"], case["tied"]), case["valid"], i)
            self.assertEqual(solve(case["pool"], case["ref"]), [case["answer"]], i)

    def test_scores_and_zero_spread(self):
        case = dict(options=list("abcdef"), valid=list("ace"), answer="e")
        values = [[[3, 0, 3, 1, 3, 2], [0, 1, 2, 3, 4, 1]]]
        np.testing.assert_equal(summarize(components([case], values)), [100]*5)
        values[0][1][-1] = 4
        np.testing.assert_equal(summarize(components([case], values)), [50, 100, 0, 100, 0])
        values[0][1][-1] = np.nan
        with self.assertRaises(ValueError):
            components([case], values)

    def test_inference_order(self):
        rows = [dict(id=i, pool="test", counts=(6, 0), length=n,
                     ids=[torch.tensor([k]*n) for k in range(1, 7)])
                for i, n in enumerate((2, 4))]
        model = toy_base().eval()
        actual = score(model, rows, "cpu", torch.float32)
        for i, row in enumerate(rows):
            expected = model(input_ids=torch.stack(row["ids"])).logits.detach().numpy()
            np.testing.assert_allclose(actual[0, i], expected[:, 0], atol=1e-6)

    def test_wrong_adapter(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify_adapter(path.parent, {"weights": "0"*64})
