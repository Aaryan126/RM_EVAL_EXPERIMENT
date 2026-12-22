import unittest

import numpy as np
import torch

from build_phase4b import check_matches
from compare_phase4b import human_results
from evaluate_phase4b import validate
from test_training import toy_base, toy_rows
from train_ab import PENALTY, attach_adapter, initial_hash, trainable, update


class TrainingTests(unittest.TestCase):
    def test_same_update_as_a(self):
        results = []
        for arm in "AHIJKL":
            model = attach_adapter(toy_base(), arm)
            optimizer = torch.optim.AdamW(trainable(model).values(), lr=5e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            torch.manual_seed(42)
            loss = update(
                model, toy_rows(), PENALTY[arm], optimizer, scaler, "cpu", torch.float32, arm
            )
            results.append((loss, initial_hash(model)))
        self.assertEqual(results, [results[0]] * 6)

    def test_changed_match(self):
        h = {"source": "helpsteer3", "tokens": [10, 20], "prompt": "Explain the water cycle"}
        i = {**h, "source": "tulu", "tokens": [20, 10]}
        with self.assertRaisesRegex(ValueError, "Changed match"):
            check_matches([h], [i])

    def test_paired_report(self):
        labels = [{"winner": 1, "direction": "shorter"}, {"winner": 0, "direction": "longer"}]
        scores = {"A": [[1, 1], [1, 0]], "H": [[0, 1], [1, 0]], "I": [[1, 0], [0, 1]]}
        text = "\n".join(human_results(labels, scores, np.array([40, 100])))
        self.assertIn("Human overall | 2 | 50.00 | 100.00 | 0.00 | +100.00", text)

    def test_reject_wrong_adapter(self):
        report = {
            "H": {"sha256": "h"},
            "validation": {"sha256": "v"},
            "code": {},
            "tokenizer_revision": "r",
        }
        cfg = {
            "arm": "H",
            "rank": 16,
            "alpha": 32,
            "penalty": 0,
            "seed": 42,
            "train_sha256": "h",
            "validation_sha256": "v",
            "dtype": "torch.bfloat16",
            "code": {},
            "revision": "r",
        }
        info = {
            "config": cfg,
            "updates": 579,
            "reload_verified": True,
            "files": {"adapter_model.safetensors": "a"},
        }
        with self.assertRaisesRegex(ValueError, "wrong adapter"):
            validate({"arm": "H", "adapter": "b"}, "H", report, info)
