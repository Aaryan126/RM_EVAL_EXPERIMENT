import unittest
from collections import Counter

from build_j import UPLOAD, match, quotas
from review_prices import ordered


class ControlTests(unittest.TestCase):
    def test_rounding(self):
        counts = Counter({"<50": 4725, "50–149": 5467, "150+": 9432})
        self.assertEqual(quotas(counts, 600), {"<50": 145, "50–149": 167, "150+": 288})
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            quotas(counts, 20000)

    def test_matching(self):
        reference = {"prompt": "Explain a rainbow", "tokens": [80, 95]}
        alternative = {**reference, "tokens": [20, 200]}
        selected, _ = match([reference, reference], [reference, alternative])
        self.assertEqual(selected, [reference, alternative])
        with self.assertRaisesRegex(ValueError, "No unused match"):
            match([reference], [{**alternative, "tokens": [200, 20]}])

    def test_offset_order(self):
        row = {
            "prompt": "chair $21, rug $19, desk $20, lamp $24, clock $17, vase $22. Spend at most $20.",
            "chosen": ["desk", "rug", "clock"],
            "rejected": ["chair", "lamp", "vase"],
        }
        scores = {"chosen": [3, 2, 1], "rejected": [4, 6, 5]}
        self.assertEqual(ordered(row, scores), [1, 2, 3, 4, 5, 6])
        row["chosen"][0] = "chair"
        with self.assertRaisesRegex(ValueError, "Incorrect price"):
            ordered(row, scores)

    def test_upload(self):
        self.assertEqual(
            {name for name in UPLOAD if name.endswith(".jsonl")},
            {
                "data/phase-j/J.jsonl",
                "data/pilot/validation.jsonl",
                "data/human-v1/pairs.jsonl",
                "data/ties-v1/pairs.jsonl",
            },
        )
