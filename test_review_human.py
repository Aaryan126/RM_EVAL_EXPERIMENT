import unittest

from review_human import features, outcomes, report


class ReviewChecks(unittest.TestCase):
    def test_strict_agreement(self):
        labels = [{"winner": i} for i in (0, 1, 1, 0)]
        scores = {"a": [[0, 1], [0, 1], [1, 0], [0, 1]], "b": [[0, 1], [0, 1], [1, 1], [1, 0]]}
        wrong, right = outcomes(labels, scores)
        self.assertEqual(wrong.tolist(), [True, False, False, False])
        self.assertEqual(right.tolist(), [False, True, False, False])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            report([], wrong, right, {"topic": [0, 0]})

    def test_reversed_pair(self):
        pair = {"prompt": "p", "chosen": ["b"], "rejected": ["a"], "tokens": [100, 50]}
        label = {"line": 4, "winner": 1, "strength": 2, "topic": "other", "direction": "shorter"}
        source = {
            "prompt": "p",
            "split": "train",
            "response_1": "a",
            "response_2": "b",
            "preference_strength": -2,
            "all_preferences_unprocessed": [{"strength": 1}],
        }
        ratings = {
            k: {"correctness": v, "helpfulness": v, "verbosity": v} for k, v in [("a", 4), ("b", 1)]
        }
        row = features(pair, label, source, ratings)
        self.assertEqual(row["correctness difference"], 3)
        self.assertTrue(row["Opposing vote"])
        self.assertEqual(row["Token gap"], "50–149")
        source["preference_strength"] = 2
        with self.assertRaisesRegex(ValueError, "source line 4"):
            features(pair, label, source, ratings)
