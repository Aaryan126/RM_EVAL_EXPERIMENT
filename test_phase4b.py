import unittest

from audit_phase4b import match, reject, strata
from prompt_screen import Benchmark


def pair(key, tokens, prompt="Explain the water cycle"):
    return {
        "prompt_id": key,
        "tokens": tokens,
        "prompt": prompt,
        "chosen": ["good"],
        "rejected": ["bad"],
    }


class AdditionTests(unittest.TestCase):
    def test_balance_and_no_reuse(self):
        h = [
            pair("a", [100, 80]),
            pair("b", [100, 80]),
            pair("c", [90, 110]),
            pair("d", [120, 155]),
        ]
        i = [pair("e", [100, 80]), pair("f", [95, 110]), pair("g", [118, 155])]
        selected, available = match(h, i)
        self.assertEqual(available, {"longer": 1, "shorter": 2})
        self.assertEqual(len(selected), 2)
        self.assertEqual(len({r["prompt_id"] for _, r in selected}), 2)
        self.assertEqual(match(list(reversed(h)), i)[0], selected)

    def test_no_loose_fallback(self):
        human = [pair("a", [100, 80])]
        for other in [
            pair("b", [80, 100]),
            pair("c", [100, 80], "Explain the water cycle in 20 words"),
            pair("d", [140, 120]),
            pair("e", [115, 65]),
            pair("f", [100, 80], "Explain Python code"),
            pair("g", [100, 80], "Write a letter"),
            pair("h", [100, 80], "Explain " + "water " * 40),
        ]:
            self.assertEqual(match(human, [other])[1]["longer"], 0)
        self.assertEqual(strata(pair("a", [200, 50]))[1], "150+")

    def test_leakage(self):
        row = pair("a", [100, 80])
        empty = Benchmark([])
        self.assertEqual(reject(row, Benchmark([row["prompt"]]), empty), "project or HelpSteer2")
        row["chosen"] = ["one two three four five six seven eight nine"]
        self.assertEqual(
            reject(row, empty, Benchmark(["one two three four five six seven eight"])), "benchmark"
        )
        row["chosen"] = ["2 + 2 = 5"]
        self.assertEqual(reject(row, empty, empty), "arithmetic")
