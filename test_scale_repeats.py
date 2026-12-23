import unittest
from unittest.mock import patch

import numpy as np

from build_scale_repeats import build
from compare_scale import SEEDS, report
from evaluate_phase4b import validate


class RepeatTests(unittest.TestCase):
    def test_changed_package(self):
        with (
            patch("build_scale_repeats.digest", return_value="changed"),
            self.assertRaisesRegex(ValueError, "original seed 42"),
        ):
            build()

    def test_wrong_seed(self):
        data = {
            "validation": {"sha256": "v"},
            "L": {"sha256": "l", "epochs": 2},
            "code": {},
            "tokenizer_revision": "r",
        }
        config = {"arm": "L", "rank": 16, "alpha": 32, "penalty": 0, "seed": 43}
        info = {"config": config, "reload_verified": True, "updates": 1120}
        with self.assertRaisesRegex(ValueError, "unexpected training run"):
            validate({}, "L", data, info, seed=44)

    def test_paired_differences(self):
        labels = [{"winner": 1, "direction": "shorter"}, {"winner": 0, "direction": "longer"}]
        scores = {
            seed: {"A": [[1, 1], [1, 0]], "K": [[0, 1], [1, 0]], "L": [[1, 0], [0, 1]]}
            for seed in SEEDS
        }
        checks = {
            seed: {a: {"test": x} for a, x in zip("AKL", (50, 100, 0), strict=True)}
            for seed in SEEDS
        }
        text = report(labels, np.array([10, 150]), scores, checks)
        self.assertIn("+100.00 [+100.00, +100.00] | +50.00 [+50.00, +50.00]", text)
        self.assertIn("50.00 | 100.00 | 0.00 | +100.00 | +50.00", text)
