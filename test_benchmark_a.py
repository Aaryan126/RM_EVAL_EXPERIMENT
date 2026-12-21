import tempfile
import unittest
from pathlib import Path

import torch

from benchmark_a import ADAPTERS, merge_checked, parse_scores, verify_adapter
from prepare import SUBSETS
from test_training import toy_base
from train_ab import attach_adapter


class BenchmarkTests(unittest.TestCase):
    def test_merge(self):
        self.check_merge("A")
        self.check_merge("C")
        self.check_merge("F")

    def check_merge(self, arm):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = attach_adapter(toy_base(), arm)
            with torch.no_grad():
                for name, weight in model.named_parameters():
                    if "lora_B" in name or "score" in name:
                        weight.fill_(0.013)
            model.save_pretrained(folder)
            with self.assertRaisesRegex(ValueError, "locked A"):
                verify_adapter(folder)
            with self.assertRaisesRegex(ValueError, "locked C1"):
                verify_adapter(folder, "C1")
            with self.assertRaisesRegex(ValueError, "locked F1"):
                verify_adapter(folder, "F1")
            inputs = {"input_ids": torch.tensor([[3, 4], [7, 8]])}
            merge_checked(toy_base(), folder, inputs, folder / "merged")

    def test_report(self):
        lines = [f"{name}: {n/2}/{n} (0.5)" for name, n in SUBSETS.items() if name != "Ties"]
        partial = "\n".join(lines)
        full = partial + "\nTies: Overall score 0.8"
        self.assertAlmostEqual(parse_scores(full)["mean_percent"], 55)
        self.assertEqual(parse_scores(full, "C1")["adapter_sha256"], ADAPTERS["C1"]["adapter_model.safetensors"])
        self.assertEqual(parse_scores(full, "F1")["adapter_sha256"], ADAPTERS["F1"]["adapter_model.safetensors"])
        for bad in (partial, full + "\n" + full, full.replace("0.8", "nan")):
            with self.assertRaises(ValueError):
                parse_scores(bad)


class ScoreChecks(unittest.TestCase):
    def test_pipeline(self):
        from checked_eval import checked_pipeline, verify_groups

        class Fake:
            def __call__(self, samples, **kwargs):
                return samples

        raw = []
        pipe = checked_pipeline(Fake, raw)()
        scores = torch.tensor([[0.5], [-1.25]], dtype=torch.bfloat16)
        self.assertIs(pipe(scores), scores)
        verify_groups([{"scores": [[0.5], [-1.25]]}], raw)
        for bad in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "logit at completion 2"):
                pipe(torch.tensor([[bad]]))
        for group in ([[None], [-1.25]], [None], [[0.5]], [[-1.25], [0.5]]):
            with self.assertRaises(ValueError):
                verify_groups([{"scores": group}], raw)
