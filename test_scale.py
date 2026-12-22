import unittest

from audit_format_supply import passes
from audit_scale import choose, skill


class ScaleTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(skill("What is a solar eclipse?"), "knowledge")
        self.assertEqual(skill("How many teams have 3 players?"), "math")
        self.assertEqual(skill("Write a short poem"), "general")

    def test_direction_and_shortfall(self):
        rows = [
            {
                "prompt": "What is the sum of the numbers?",
                "category": "tulu_knowledge",
                "tokens": [10, 11],
            }
        ]
        rows += [
            {"prompt": "What is a solar eclipse?", "category": "tulu_knowledge", "tokens": lengths}
            for lengths in [[12, 11], [15, 10], [20, 30]]
        ]
        self.assertEqual(choose(rows, {"tulu_knowledge": 2}), [rows[1], rows[3]])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            choose(rows, {"tulu_knowledge": 4})

    def test_format(self):
        prompt = "Your response should contain 2 paragraphs. You separate paragraphs using the markdown divider: * * *"
        self.assertEqual(passes(prompt, "a\n* * *\nb"), ("paragraph", True))
        self.assertFalse(passes(prompt, "a\n* * *\n")[1])
        prompt = "Responses and only responses should be separated by 6 asterisk symbols: ******"
        self.assertEqual(passes(prompt, "one******two"), ("separator", True))
        self.assertFalse(passes(prompt, "one******two******three")[1])
