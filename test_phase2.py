"""Independent label and optimizer checks. No cluster access."""

import re
import unittest

import torch

from build_phase2 import generate
from ranking import objective
from test_training import toy_base, toy_rows
from train_ab import attach_adapter, prompt_losses, trainable, update


class PhaseTwoTests(unittest.TestCase):
    def test_cases(self):
        fresh, rules, math = generate([])
        self.assertEqual((len(fresh), len(rules), len(math)), (100, 200, 200))
        for a, b in zip(rules[::2], rules[1::2], strict=True):
            self.assertEqual(a["chosen"], b["rejected"])
            self.assertEqual(a["rejected"], b["chosen"])
            facts = a["prompt"].splitlines()[:-1]
            self.assertEqual(facts, b["prompt"].splitlines()[:-1])
            self.assertEqual(len(set(a["chosen"] + a["rejected"])), 6)
            for name in a["chosen"] + a["rejected"]:
                if facts[0] == "Student / Classes":
                    memberships = (
                        next(line for line in facts if line.startswith(name + " / ")).count(",") + 1
                    )
                else:
                    memberships = sum(name in line.split(" = ")[1].split(", ") for line in facts)
                self.assertEqual(memberships, 2 if name in a["chosen"] else 1)
        expressions = set()
        for row in fresh + math:
            if "prompts" in row:
                prompt = row["prompts"][0]
                good, bad = row["answers"][::2], row["answers"][1::2]
            else:
                prompt, good, bad = row["prompt"], row["chosen"], row["rejected"]
            expr = re.search(r"(\d+) (.) (\d+)", prompt)
            self.assertNotIn(expr[0], expressions)
            expressions.add(expr[0])
            x, y = int(expr[1]), int(expr[3])
            result = {"+": x + y, "-": x - y, "×": x * y, "÷": x / y}[expr[2]]
            self.assertEqual(int(good[0]), result)
            self.assertEqual(abs(int(bad[0]) - result), 1)
            for number, sentence in (good, bad):
                self.assertIn(expr[0], sentence)
                self.assertTrue(sentence.endswith(" " + number + "."))

    def test_losses(self):
        scores = torch.arange(12.0, requires_grad=True)
        rows = [
            {"counts": (n, n), "pool": p}
            for n, p in [(1, "instructions"), (3, "classes"), (2, "equivalent_math")]
        ]
        original = objective(scores, [r["counts"] for r in rows], 0)
        for arm in "DF":
            torch.testing.assert_close(prompt_losses(scores, rows, 0, arm), original)
        e = prompt_losses(scores[:8], rows[:2], 0, "E")
        torch.testing.assert_close(e[0], original[0])
        torch.testing.assert_close(e[1], -scores[2:8].log_softmax(0)[:3].mean())
        g = prompt_losses(scores, rows, 0, "G")
        torch.testing.assert_close(g - original, torch.tensor([0.0, 0.0, 0.025]))
        rows[1]["pool"] = "equivalent_math"
        with self.assertRaisesRegex(ValueError, "two equivalent"):
            prompt_losses(scores, rows, 0, "G")

    def test_updates(self):
        for arm in "DEFG":
            model = attach_adapter(toy_base(), arm)
            rows = toy_rows()
            if arm in "FG":
                rows[-1].update(pool="equivalent_math", counts=(2, 2), ids=rows[-1]["ids"][:4])
            before = model.score.weight.clone()
            optimizer = torch.optim.AdamW(trainable(model).values(), lr=5e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            update(model, rows, 0, optimizer, scaler, "cpu", torch.float32, arm)
            self.assertFalse(torch.equal(before, model.score.weight))
