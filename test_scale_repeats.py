import unittest
from unittest.mock import patch

import numpy as np

from build_scale_repeats import build
from compare_scale import SEEDS, report
from evaluate_phase4b import validate
from review_scale import position_checks


class RepeatTests(unittest.TestCase):
    def test_position_uses_prompt_order(self):
        rows = [
            {
                "prompt_id": i,
                "prompt": f"{items}, box $7, mat $9, fan $12, mug $14. I can spend at most $10.",
                "chosen": ["box", "mat", "rug"],
                "rejected": ["fan", "mug", "bag"],
            }
            for i, items in enumerate(["bag $11, rug $10", "rug $10, bag $11"])
        ]
        scores = {
            0: {"chosen": [0, 1, 2], "rejected": [0, 1, 3]},
            1: {"chosen": [0, 1, 2], "rejected": [0, 1, 2]},
        }
        result = position_checks(rows, scores)
        self.assertEqual(result["First item top credit"], 75)
        self.assertEqual(result["Affordable on top when first affordable"], 0)

    def test_changed_package(self):
        with (
            patch("build_scale_repeats.digest", return_value="changed"),
            self.assertRaisesRegex(ValueError, "original seed 42"),
        ):
            build()

    def test_wrong_seed(self):
        data = {
            "validation": {"sha256": "v"},
            "K": {"sha256": "k", "epochs": 1},
            "code": {},
            "tokenizer_revision": "r",
        }
        config = {"arm": "K", "rank": 16, "alpha": 32, "penalty": 0, "seed": 43}
        info = {"config": config, "reload_verified": True, "updates": 1119}
        with self.assertRaisesRegex(ValueError, "unexpected training run"):
            validate({}, "K", data, info, seed=44)

    def test_paired_differences(self):
        labels = [{"winner": 1, "direction": "shorter"}, {"winner": 0, "direction": "longer"}]
        scores = {seed: {"A": [[1, 1], [1, 0]], "K": [[0, 1], [1, 0]]} for seed in SEEDS}
        checks = {
            seed: {a: {"test": x} for a, x in zip("AK", (50, 100), strict=True)} for seed in SEEDS
        }
        text = report(labels, np.array([10, 150]), scores, checks)
        self.assertIn("+50.00 [+50.00, +50.00] | +50.00 [+50.00, +50.00]", text)
        self.assertIn("50.00 | 100.00 | +50.00", text)
