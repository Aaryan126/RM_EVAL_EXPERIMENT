import tempfile
import unittest
from pathlib import Path

import torch

from benchmark_a import merge_checked, parse_scores, verify_adapter
from prepare import SUBSETS
from test_training import toy_base
from train_ab import attach_adapter


class BenchmarkTests(unittest.TestCase):
    def test_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = attach_adapter(toy_base())
            with torch.no_grad():
                for name, weight in model.named_parameters():
                    if "lora_B" in name or "score" in name:
                        weight.fill_(0.013)
            model.save_pretrained(folder)
            with self.assertRaisesRegex(ValueError, "locked A"):
                verify_adapter(folder)
            inputs = {"input_ids": torch.tensor([[3, 4], [7, 8]])}
            merge_checked(toy_base(), folder, inputs, folder / "merged")

    def test_report(self):
        lines = [f"{name}: {n/2}/{n} (0.5)" for name, n in SUBSETS.items() if name != "Ties"]
        partial = "\n".join(lines)
        full = partial + "\nTies: Overall score 0.8"
        self.assertAlmostEqual(parse_scores(full)["mean_percent"], 55)
        for bad in (partial, full + "\n" + full, full.replace("0.8", "nan")):
            with self.assertRaises(ValueError):
                parse_scores(bad)
