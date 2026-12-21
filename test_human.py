import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build_human import direct_index, freeze, select
from compare_human import report
from evaluate_human import RUNS, validate


class HumanChecks(unittest.TestCase):
    def test_pairing(self):
        cases, ratings = [], []
        for i in range(8):
            prompt = f"What is item {i}?"
            cases.append(
                {
                    "prompt": prompt,
                    "chosen": ["yes"],
                    "rejected": ["no"],
                    "tokens": [3, 4] if i % 2 else [4, 3],
                }
            )
            ratings.append(
                {
                    "prompt": prompt,
                    "split": "train",
                    "response_1": "no" if i % 2 else "yes",
                    "response_2": "yes" if i % 2 else "no",
                    "preference_strength": 1 if i % 2 else -1,
                }
            )
        ratings[4]["preference_strength"] = 0
        ratings[5]["preference_strength"] = -1
        ratings[6]["split"] = "validation"
        ratings[7]["response_2"] = "different"
        index = direct_index(ratings)
        selected, hidden, excluded, counts = select(cases, index, 1, 1)
        self.assertEqual(counts, {"agree": 4, "tie": 1, "disagree": 1, "unmatched": 2})
        self.assertEqual({r["direction"] for r in selected}, {"shorter", "longer"})
        self.assertEqual(len({r["prompt_id"] for r in selected + hidden + excluded}), 6)
        with self.assertRaisesRegex(ValueError, "Only"):
            select(cases, index, 2, 1)

    def test_freeze_and_score_failures(self):
        with TemporaryDirectory() as tmp:
            freeze(Path(tmp), "f", [1])
            with self.assertRaisesRegex(ValueError, "Frozen"):
                freeze(Path(tmp), "f", [2])
        record = {"run": "42-A", "adapter": "a", "suite": "s", "scores": [[1, np.nan]]}
        manifest = {"prompts": 1, "adapters": {"42-A": "a"}, "sha256": "s"}
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate(record, "42-A", manifest)

    def test_paired_differences(self):
        labels = [
            {"winner": i, "direction": d, "strength": 1, "topic": "other"}
            for i, d in enumerate(["shorter", "longer"])
        ]
        scores = {k: [[1, 1], [0, 1]] if k.endswith("A") else [[1, 0], [0, 1]] for k in RUNS}
        self.assertIn(
            "| All | 2 | 50.00 | 100.00 | 100.00 | +50.00 [+50.00, +50.00]", report(labels, scores)
        )
