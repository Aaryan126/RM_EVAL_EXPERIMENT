"""Check candidate screening and the labels implied by each printed prompt."""
import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit_candidates import candidate_files, prompt_key
from make_ties import generate


def is_correct(family, prompt, answer):
    """Read the question as written so a broken template fails the test."""
    if family == "teams":
        return all(answer in sentence.split(" is ")[1].split(", ")
                   for sentence in prompt.split(". ")[:2])
    if family == "sums":
        target = int(re.search(r"equals (\d+)", prompt)[1])
        return sum(map(int, answer.split(" + "))) == target
    if family == "codes":
        letter = re.search(r"occurrences of ([A-Z])", prompt)[1]
        return answer.count(letter) == 2
    if family == "timetable":
        low, high = re.findall(r"\d\d:\d\d", prompt)[:2]
        return low <= answer < high
    if family == "prices":
        prices = dict(re.findall(r"(\w+) \$(\d+)", prompt))
        budget = int(re.search(r"at most \$(\d+)", prompt)[1])
        return int(prices[answer]) <= budget
    raise ValueError(family)


class DataChecks(unittest.TestCase):
    def test_all_groups(self):
        rows = list(generate())
        self.assertEqual(len({prompt_key(row["prompt"]) for row in rows}), 1000)
        self.assertEqual(set(Counter(row["family"] for row in rows).values()), {200})
        for row in rows:
            prompt = row["prompt"]
            self.assertEqual(len(set(row["valid"] + row["invalid"])), 6)
            for label in ("valid", "invalid"):
                self.assertEqual(len(row[label]), 3)
                for answer in row[label]:
                    self.assertIn(answer, prompt)
                    self.assertEqual(is_correct(row["family"], prompt, answer), label == "valid", row)

    def test_prompt_key(self):
        self.assertEqual(prompt_key(" ＡbC\tD "), prompt_key("abc d"))

    def test_bad_inputs(self):
        with TemporaryDirectory() as tmp, patch("audit_candidates.ROOT", Path(tmp)):
            path = Path(tmp) / "data/candidates/demo/sample"
            spec = {"sha256": {"sample": "0" * 64}}
            with self.assertRaises(FileNotFoundError):
                list(candidate_files("demo", spec, False))
            path.parent.mkdir(parents=True)
            path.write_text("broken")
            with self.assertRaises(ValueError):
                list(candidate_files("demo", spec, False))
