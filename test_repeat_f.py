import unittest

import numpy as np

from compare_repeat_f import SEEDS, report_text
from evaluate_phase2 import check_config, evaluate


class RepeatTest(unittest.TestCase):
    def test_wrong_pair(self):
        with self.assertRaisesRegex(ValueError, "Unexpected experiment"):
            evaluate("FG", 43)

    def test_wrong_seed(self):
        report = {"FG": {"sha256": "train"}, "validation": {"sha256": "val"}, "tokenizer_revision": "v"}
        with self.assertRaisesRegex(ValueError, "unexpected seed"):
            check_config({"seed": 43}, "F", report, 44)

    def test_matched_draws(self):
        # Two seeds disagree on each prompt. Their mean change is exactly zero.
        runs = {s: {arm: {"Accuracy": np.array([0, 1])} for arm in "AF"} for s in SEEDS}
        runs[42]["A"]["Accuracy"] = np.array([1, 0])
        runs[43]["F"]["Accuracy"] = np.array([1, 0])
        self.assertIn("[+0.00, +0.00]", report_text(runs))
