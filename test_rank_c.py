import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel

from test_training import toy_base, toy_rows
from train_ab import PENALTY, attach_adapter, check_reference, predict, trainable, update


class RankTest(unittest.TestCase):
    def test_rank_and_reload(self):
        a = attach_adapter(toy_base())
        c = attach_adapter(toy_base(), "C")
        self.assertTrue(torch.equal(a.score.weight, c.score.weight))
        self.assertEqual((c.peft_config["default"].r, c.peft_config["default"].lora_alpha), (64, 128))
        self.assertEqual(PENALTY["C"], PENALTY["A"])
        optimizer = torch.optim.AdamW(trainable(c).values(), lr=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        update(c, toy_rows(), PENALTY["C"], optimizer, scaler, "cpu", torch.float32)
        with TemporaryDirectory() as tmp:
            c.save_pretrained(tmp, save_embedding_layers=False)
            loaded = PeftModel.from_pretrained(toy_base(), Path(tmp))
            self.assertEqual(list(predict(c, toy_rows(), "cpu", torch.float32)),
                             list(predict(loaded, toy_rows(), "cpu", torch.float32)))

    def test_wrong_seed(self):
        config = {"arm": "A", "seed": 42, "code": {"ranking.py": "x", "smoke.py": "y"}}
        reference = {"config": config, "updates": 560, "reload_verified": True}
        check_reference(dict(config, arm="C"), reference)
        with self.assertRaisesRegex(ValueError, "seed"):
            check_reference(dict(config, arm="C", seed=43), reference)


class ComparisonTest(unittest.TestCase):
    def test_paired_prompts(self):
        from compare_ac import paired

        result = paired({"a": False, "b": True}, {"b": True, "a": True})
        self.assertIn("1/2 | 2/2 | +50.00 | 0 | 1", result)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            paired({"a": True}, {"b": True})


class SeedTest(unittest.TestCase):
    def test_seed_controls_order_and_head(self):
        from train_ab import batches

        rows = [{"length": 1, "id": i} for i in range(64)]
        self.assertEqual(batches(rows), batches(rows, 42))
        self.assertNotEqual(batches(rows, 43), batches(rows, 44))
        heads = []
        for seed in (43, 44):
            a = attach_adapter(toy_base(), "A", seed)
            c = attach_adapter(toy_base(), "C", seed)
            self.assertTrue(torch.equal(a.score.weight, c.score.weight))
            heads.append(a.score.weight.detach().clone())
        self.assertFalse(torch.equal(*heads))


class RankStudyTest(unittest.TestCase):
    def test_resample_prompts_across_seeds(self):
        from compare_ranks import summarize

        a = {"x": False, "y": True}
        c = {"y": False, "x": True}
        _, _, interval = summarize([(a, c), (c, a), (a, a)])
        # Every prompt has zero net wins even though individual seeds disagree.
        self.assertEqual(interval.tolist(), [0, 0])
        with self.assertRaisesRegex(ValueError, "identical"):
            summarize([(a, c), (a, {"x": False})])
