"""Prompt-only overlap checks for RewardBench 2 and the pilot splits."""

import re
from collections import defaultdict

import pyarrow.parquet as pq

from audit_candidates import prompt_key
from prepare import ASSETS, ROOT, digest


def words(text):
    return re.findall(r"\w+", prompt_key(text))


def windows(tokens, size):
    for start in range(len(tokens) - size + 1):
        yield tuple(tokens[start : start + size])


class SimilarPrompts:
    """Index word sets by prefix. Every match at the threshold shares a prefix word."""

    def __init__(self):
        self.index = defaultdict(list)

    @staticmethod
    def prefix(tokens):
        # Length first puts many common short words last.
        return sorted(tokens, key=lambda t: (-len(t), t))[: len(tokens) // 5 + 1]

    def add(self, tokens):
        tokens = frozenset(tokens)
        for token in self.prefix(tokens):
            self.index[token].append(tokens)

    def matches(self, tokens):
        tokens = frozenset(tokens)
        for token in self.prefix(tokens):
            for other in self.index.get(token, ()):
                if 5 * min(len(tokens), len(other)) < 4 * max(len(tokens), len(other)):
                    continue
                common = len(tokens & other)
                if 5 * common >= 4 * (len(tokens) + len(other) - common):
                    return True
        return False


class Benchmark:
    def __init__(self, prompts):
        self.exact = {prompt_key(p) for p in prompts}
        self.fragments = defaultdict(set)
        self.similar = SimilarPrompts()
        for prompt in self.exact:
            tokens = words(prompt)
            self.similar.add(tokens)
            if len(tokens) >= 8:
                self.fragments[8].update(windows(tokens, 8))
            elif len(tokens) >= 4:
                self.fragments[len(tokens)].add(tuple(tokens))

    def reason(self, prompt):
        if prompt_key(prompt) in self.exact:
            return "benchmark_exact"
        tokens = words(prompt)
        if self.similar.matches(tokens):
            return "benchmark_similar"
        # A one-word benchmark question can be a common word like "what".
        # Match short prompts as complete lines, never as arbitrary substrings.
        if any(prompt_key(line) in self.exact for line in prompt.splitlines()):
            return "benchmark_fragment"
        for size, known in self.fragments.items():
            if any(span in known for span in windows(tokens, size)):
                return "benchmark_fragment"
        return None


def load_benchmark():
    spec = ASSETS["benchmark"]
    filename = "data/test-00000-of-00001.parquet"
    path = ROOT / spec["directory"] / filename
    if digest(path) != spec["sha256"][filename]:
        raise ValueError(f"Checksum mismatch: {path}")
    prompts = pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
    return Benchmark(prompts)
