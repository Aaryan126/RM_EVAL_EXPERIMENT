import unittest

from audit_mix import contrast


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.good = {"prompt": "Sum?", "response": "Four", "correctness": 4, "helpfulness": 3}
        self.bad = {"prompt": "Sum?", "response": "Five", "correctness": 1, "helpfulness": 2}

    def test_order(self):
        for pair in ([self.good, self.bad], [self.bad, self.good]):
            result = contrast(pair)
            self.assertEqual(result["chosen"], ["Four"])
            self.assertEqual(result["rejected"], ["Five"])

    def test_ambiguous_or_unmatched(self):
        for change in ({"helpfulness": 3}, {"correctness": 3}, {"prompt": "Other?"}, {"response": " FOUR "}):
            self.assertIsNone(contrast([self.good, self.bad | change]))
        self.assertIsNone(contrast([self.good]))
