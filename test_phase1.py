import json
import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from build_phase1 import generate
from compare_phase1 import compare, length_metrics, rule_metrics
from evaluate_phase1 import DATA, RUNS, digest, read_cases, score, validate
from test_training import toy_base


class PhaseTests(unittest.TestCase):
    def test_visible_labels(self):
        cases = read_cases()[0] if (DATA / "cases.jsonl").exists() else list(generate([]))
        self.assertEqual(len({p for c in cases for p in c["prompts"]}), 1000)
        self.assertEqual(set(Counter(c["family"] for c in cases).values()), {50})
        for c in cases[:200]:
            left, right, table, other = c["prompts"]
            for a, b in ((left, right), (table, other)):
                self.assertEqual(a.replace("both groups", "exactly one of the two groups"), b)
            names = Counter(n for line in left.splitlines()[1:3] for n in line.split(": ")[1].split(", "))
            rows = [line.split(" | ") for line in table.splitlines()[2:-1]]
            self.assertEqual(len(rows), 6)
            self.assertEqual({n: (x == "yes") + (y == "yes") for n, x, y in rows}, names)
            self.assertEqual(set(names), set(c["answers"]))
            self.assertEqual([names[n] == 2 for n in c["answers"]], c["both"])
            self.assertEqual(sum(c["both"]), 3)
        for c in cases[200:]:
            expression = c["prompts"][0][8:-1]
            a, op, b = expression.split()
            a, b = int(a), int(b)
            good, bad, long, wrong = c["answers"]
            result = {"+": a+b, "-": a-b, "×": a*b, "÷": a/b}[op]
            self.assertEqual(int(good), result)
            self.assertEqual(abs(result-int(bad)), 1)
            self.assertIn(expression, long)
            self.assertEqual(re.findall(r"\d+", long), [str(a), str(b), good])
            self.assertEqual(wrong, long[:-len(good)-1] + bad + ".")

    def test_shortcuts(self):
        cases = [{"both": [True]*3 + [False]*3}]
        a, b = [1]*3 + [0]*3, [0]*3 + [1]*3
        result = rule_metrics(cases, [[a, a, a, b]])
        self.assertEqual(result["Lists correct reversals"][0], 0)
        self.assertEqual(result["Table minus lists, reversals"][0], 1)
        self.assertEqual(result["Lists always prefer both"][0], 1)
        length = length_metrics([[1, 0, 3, 2], [3, 0, 3, 0], [1]*4])
        self.assertEqual(length["Long minus short, crossed"].tolist(), [1, 0, 0])
        self.assertEqual(length["Both crossed comparisons correct"].tolist(), [False, True, False])

    def test_mixed_inference(self):
        rows = [dict(id=i, pool="rules" if i < 4 else "length", length=n,
                     counts=(k, 0), ids=[torch.tensor([t]*n) for t in range(1, k+1)])
                for i, (n,k) in enumerate(((2,6), (5,6), (1,6), (4,6), (3,4)))]
        model = toy_base().eval()
        scores = score(model, rows, "cpu", torch.float32)
        for row, values in zip(rows, scores["rules"][0] + scores["length"], strict=True):
            expected = model(input_ids=torch.stack(row["ids"])).logits.detach().numpy()
            np.testing.assert_allclose(values, expected[:, 0], atol=1e-6)

    @unittest.skipUnless((DATA / "manifest.json").exists(), "Build Phase 1 first")
    def test_report(self):
        _, meta = read_cases()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "phase1.zip"
            with ZipFile(path, "w") as archive:
                for key in RUNS:
                    payload = dict(run=key, adapter=meta["adapters"][key], suite=meta["sha256"],
                                   rules=np.zeros((200,4,6)).tolist(), length=[[2,0,2,0]]*200)
                    archive.writestr(f"{key}.json", json.dumps(payload))
            path.with_suffix(".zip.sha256").write_text(digest(path))
            self.assertIn("Both crossed comparisons correct | 100.00", compare(folder))
            payload["rules"][0][0][0] = float("nan")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                validate(payload, key, meta)
            with self.assertRaisesRegex(ValueError, "wrong run"):
                validate(dict(payload, suite="wrong"), key, meta)
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                compare(folder)
