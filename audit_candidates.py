"""Check candidate files and count shared prompts. This script writes no training data."""
import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
import subprocess
import unicodedata

import pyarrow.parquet as pq

from prepare import ASSETS, ROOT, digest


def prompt_key(text):
    """Ignore case, Unicode variants and extra spaces for the first overlap check."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def candidate_files(name, spec, download):
    """Verify each pinned file before reading any rows from it."""
    for filename, expected in spec["sha256"].items():
        path = ROOT / "data/candidates" / name / filename
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"
            part = path.with_name(path.name + ".part")
            subprocess.run(["curl", "-q", "-fsSL", "--retry", "3", "--proto", "=https",
                            "--output", str(part), url], check=True)
            if digest(part) != expected:
                raise ValueError(f"Bad download: {part}")
            part.replace(path)
        elif not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run with --download to fetch it.")
        elif digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
        yield path


def read_rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["source", "chosen"]):
            yield from batch.to_pylist()


def extract_prompt(name, row):
    """Match the single-turn benchmark. HelpSteer2 supplies a raw prompt string."""
    if name == "helpsteer2":
        return row["prompt"]
    if name == "helpsteer3":
        if row["domain"] not in {"general", "stem"} or row["language"] != "english":
            return None
        context = row["context"]
    else:
        context = row["chosen"][:-1]
    if len(context) == 1 and context[0]["role"] == "user":
        return context[0]["content"]
    return None


def audit_source(name, files, test_keys):
    keys = set()
    counts = Counter()
    for path in files:
        for row in read_rows(path):
            counts["rows"] += 1
            prompt = extract_prompt(name, row)
            if not prompt or not prompt.strip():
                continue
            counts["in_scope"] += 1
            if name == "helpsteer3" and row["overall_preference"] == 0:
                counts["equal_ratings"] += 1
            keys.add(prompt_key(prompt))
    print(name, dict(counts), "unique", len(keys), "test matches", len(test_keys & keys))
    return keys


def main(download):
    spec = ASSETS["benchmark"]
    filename = "data/test-00000-of-00001.parquet"
    path = ROOT / spec["directory"] / filename
    if digest(path) != spec["sha256"][filename]:
        raise ValueError(f"Checksum mismatch: {path}")
    # Only the prompt column is needed to check for leaks.
    prompts = pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
    test_keys = {prompt_key(text) for text in prompts}
    candidates = json.loads((ROOT / "candidates.json").read_text())
    groups = {}
    for name, spec in candidates.items():
        groups[name] = audit_source(name, candidate_files(name, spec, download), test_keys)
    original = ROOT / "data/candidates/original/ties.jsonl"
    if original.exists():
        with original.open(encoding="utf-8") as stream:
            keys = [prompt_key(json.loads(line)["prompt"]) for line in stream]
        groups["original"] = set(keys)
        print("original rows", len(keys), "unique", len(set(keys)),
              "test matches", len(test_keys & set(keys)))
    else:
        print("Original groups skipped. Run make_ties.py to include them.")
    for left, right in combinations(groups, 2):
        print(left, right, "shared prompts", len(groups[left] & groups[right]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing training splits")
    main(parser.parse_args().download)
