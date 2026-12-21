import io
import unittest
from contextlib import redirect_stdout

from audit_training import summarize


class AuditTest(unittest.TestCase):
    def test_length_groups(self):
        rows = [dict(prompt_id=str(i), pool="math", tokens=lengths)
                for i, lengths in enumerate(([10, 9], [4, 6], [5, 5]))]
        wins = {"A": {"0": True, "1": False, "2": True},
                "C": {"0": False, "1": True, "2": True}}
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(rows, wins)
        self.assertIn("all longer 1 100 0", output.getvalue())
        self.assertIn("all shorter 1 0 100", output.getvalue())
        self.assertIn("all equal 1 100 100", output.getvalue())
        del wins["C"]["1"]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            summarize(rows, wins)
