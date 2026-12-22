import unittest

import numpy as np

from build_repeat_i import UPLOAD
from compare_repeat_i import report
from evaluate_phase4b import validate


class RepeatTests(unittest.TestCase):
    def test_private_inputs(self):
        self.assertEqual(
            {name for name in UPLOAD if name.endswith(".jsonl")},
            {
                "data/pilot/validation.jsonl",
                "data/phase4b/I.jsonl",
                "data/human-v1/pairs.jsonl",
                "data/ties-v1/pairs.jsonl",
            },
        )

    def test_wrong_seed(self):
        info = {
            "reload_verified": True,
            "updates": 579,
            "config": {"seed": 42, "arm": "I", "rank": 16, "alpha": 32, "penalty": 0},
        }
        split = {
            "I": {"sha256": "i"},
            "validation": {"sha256": "v"},
            "code": {},
            "tokenizer_revision": "r",
        }
        with self.assertRaisesRegex(ValueError, "unexpected training run"):
            validate({}, "I", split, info, 43)

    def test_first_seed_does_not_change_repeat_estimate(self):
        labels = [{"winner": 0, "direction": "shorter"}, {"winner": 1, "direction": "longer"}] * 2
        hits = [[1, 0], [0, 1]] * 2
        misses = [[0, 0]] * 4
        scores = {s: {"A": misses, "I": hits if s == 42 else misses} for s in (42, 43, 44)}
        checks = {s: {"A": {}, "I": {}} for s in scores}
        text = report(labels, np.array([1, 2, 50, 150]), scores, checks)
        self.assertIn("| Under 50 | 2 |", text)
        self.assertIn("+0.00 [+0.00, +0.00] | +33.33 [+33.33, +33.33]", text)
