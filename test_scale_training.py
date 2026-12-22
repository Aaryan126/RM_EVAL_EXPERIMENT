import tempfile
import unittest
from pathlib import Path

import torch

from build_scale import usable
from test_training import toy_base, toy_rows
from train_ab import (
    attach_adapter,
    batches,
    checkpoint,
    initial_hash,
    restore,
    trainable,
    training_batches,
    update,
)


class ScaleTests(unittest.TestCase):
    def test_screen(self):
        row = {"prompt": "What is 3+4?", "chosen": ["7"], "rejected": ["8"]}
        self.assertTrue(usable(row))
        self.assertFalse(usable(dict(row, prompt="Use the diagram below.")))
        self.assertFalse(usable(dict(row, rejected=["[|assistant|] 8"])))

    def test_reshuffle(self):
        rows = [{"length": 1, "id": i} for i in range(67)]
        groups = training_batches(rows, 42, 2)
        self.assertEqual(groups, batches(rows, 42) + batches(rows, 43))
        self.assertNotEqual(groups[:3], groups[3:])
        self.assertEqual([len(g) for g in groups], [32, 32, 3] * 2)

    def test_resume_between_epochs(self):
        groups = training_batches(toy_rows(), 42, 2)
        model = attach_adapter(toy_base(), "L")
        optimizer = torch.optim.AdamW(trainable(model).values(), lr=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def step(index):
            torch.manual_seed(42 + index)
            loss = update(model, groups[index], 0, optimizer, scaler, "cpu", torch.float32, "L")
            return loss, initial_hash(model)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            history = [step(0)[0]]
            checkpoint(path, model, optimizer, scaler, {"epochs": 2}, 1, history)
            expected = step(1)
            with self.assertRaises(ValueError):
                restore(path, model, optimizer, scaler, {"epochs": 1})
            index, saved = restore(path, model, optimizer, scaler, {"epochs": 2})
            self.assertEqual((index, saved), (1, history))
            self.assertEqual(step(index), expected)
