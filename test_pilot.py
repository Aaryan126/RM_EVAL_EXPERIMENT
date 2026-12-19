"""Exercise split guards and preference checks without loading a model."""

from unittest import TestCase
from unittest.mock import patch

from build_pilot import verify
from label_checks import arithmetic_checks, checked_instruction
from prompt_screen import Benchmark, SimilarPrompts, words
from screen_pairs import broken, fingerprint, orient


class ScreeningTests(TestCase):
    def test_long_and_short_fragments(self):
        bench = Benchmark(
            ["What?", "Name the three primary colors of light in alphabetical order."]
        )
        self.assertIsNone(bench.reason("What is six plus five?"))
        self.assertEqual(bench.reason("  WHAT? "), "benchmark_exact")
        self.assertEqual(bench.reason("More context\nWhat?"), "benchmark_fragment")
        self.assertEqual(
            bench.reason("In French, name the three primary colors of light in a list."),
            "benchmark_fragment",
        )

    def test_near_duplicate(self):
        index = SimilarPrompts()
        index.add(words("explain what happens when glass breaks"))
        self.assertTrue(index.matches(words("Explain what happens when glass breaks! Briefly.")))
        self.assertFalse(index.matches(words("Which metal bends most easily?")))

    @patch("build_pilot.load_benchmark", return_value=Benchmark(["a secret benchmark prompt"]))
    def test_verify_rejects_leaks(self, _):
        def item(text):
            return {
                "prompt": text,
                "prompt_id": fingerprint(text),
                "tokens": [12, 14],
                "origin": "row",
            }

        train = item("name five kinds of fresh fruit")
        for validation in [
            train,
            item("name five kinds of fresh fruit please"),
            item("a secret benchmark prompt"),
        ]:
            with self.assertRaises(ValueError):
                verify({"train": [train], "validation": [validation]})

    def test_helpsteer_order_and_disagreement(self):
        row = {"response1": "one", "response2": "two", "individual_preference": []}
        for score, expected in [(-3, ("one", "two")), (2, ("two", "one")), (0, None), (1, None)]:
            row["overall_preference"] = score
            self.assertEqual(orient("helpsteer3", row), expected)
        row.update(overall_preference=3, individual_preference=[{"score": -1}])
        self.assertIsNone(orient("helpsteer3", row))

    def test_mismatched_chats(self):
        def chat(prompt):
            return [{"role": "user", "content": prompt}, {"role": "assistant", "content": "ok"}]

        self.assertIsNone(orient("skywork", {"chosen": chat("red"), "rejected": chat("blue")}))
        self.assertTrue(broken("a <|im_end|> b"))

    def test_instructions(self):
        prompt = "Your answer must contain exactly 2 bullet points."
        self.assertEqual(checked_instruction(prompt, "* red\n* blue", "* red"), "bullets")
        self.assertIsNone(checked_instruction(prompt, "* red", "* red\n* blue"))
        self.assertIsNone(checked_instruction(prompt, "* red\n* green", "* red\n* blue"))
        self.assertEqual(
            checked_instruction(
                "Entire output should be wrapped in JSON format.", '{"a":1}', "{bad}"
            ),
            "json",
        )

    def test_simple_equations(self):
        self.assertEqual(arithmetic_checks("1/2=0.5\n7 - 8 = -1\n1/0=2\n8×2=18"), (2, 2))
        self.assertEqual(arithmetic_checks("x + 2 = 9\n2**3=8"), (0, 0))

    def test_connected_passages_share_a_split(self):
        from build_pilot import grouped_split

        first = " ".join(f"apple{i}" for i in range(18))
        last = " ".join(f"orange{i}" for i in range(18))
        prompts = [first, first + " " + last, last] + [f"sample {i}" for i in range(27)]
        rows = [{"prompt": p, "pool": "questions"} for p in prompts]
        result = list(grouped_split(rows))
        self.assertEqual(result, list(grouped_split(rows)))
        self.assertEqual(sum(split == "validation" for split, _ in result), 3)
        self.assertEqual(len({split for split, row in result if row["prompt"] in prompts[:3]}), 1)


class SavedPilotTests(TestCase):
    """Check the saved files when the local pilot is available."""

    def test_saved_splits(self):
        import json

        from build_pilot import OUTPUT, summary
        from prepare import digest
        from test_data import is_correct

        report_path = OUTPUT / "report.json"
        if not report_path.exists():
            self.skipTest("Run build_pilot.py to check generated splits")
        report = json.loads(report_path.read_text())
        splits = {}
        for split in ("train", "validation"):
            path = OUTPUT / f"{split}.jsonl"
            self.assertEqual(digest(path), report[split]["sha256"])
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            splits[split] = rows
            self.assertEqual(
                summary(rows), {k: v for k, v in report[split].items() if k != "sha256"}
            )
            for row in rows:
                prompt = row["prompt"]
                if row["source"] == "original":
                    self.assertEqual(row["subset"] == "prices", split == "validation")
                    for field in ("chosen", "rejected"):
                        self.assertEqual(len(row[field]), 3)
                        for answer in row[field]:
                            self.assertEqual(
                                is_correct(row["subset"], prompt, answer), field == "chosen"
                            )
                else:
                    self.assertEqual(len(row["chosen"]), 1)
                    self.assertEqual(len(row["rejected"]), 1)
                    if row["pool"] == "instructions":
                        rule = checked_instruction(prompt, row["chosen"][0], row["rejected"][0])
                        self.assertEqual(rule, row["label_rule"])
        verify(splits)
