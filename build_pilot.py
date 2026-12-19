"""Build the pilot with Python 3.12 from the project root.

Run prepare.py and audit_candidates.py --download once. Then run this script.
Each JSONL record keeps the full list of preferred and rejected answers together.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import batched
from random import Random
from statistics import median

from transformers import AutoTokenizer

from audit_candidates import prompt_key
from label_checks import arithmetic_checks
from make_ties import generate
from prepare import ASSETS, ROOT, digest
from prompt_screen import SimilarPrompts, load_benchmark, windows, words
from screen_pairs import MATH, WORK, fingerprint, screen

SEED = 42
LIMIT = 2048
OUTPUT = ROOT / "data/pilot"
TARGETS = {
    "instructions": 4000,
    "wildguard": 2000,
    "offsetbias": 2000,
    "human_stem": 900,
    "human_general": 2100,
    "magpie": 4000,
    "tulu_math": 2000,
    "tulu_questions": 2000,
}
QUESTION = re.compile(
    r"\b(?:what|which|where|who|when|why|how|explain|describe|difference)\b", re.IGNORECASE
)


def load_tokenizer():
    spec = ASSETS["1.7B"]
    folder = ROOT / spec["directory"]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if digest(folder / name) != spec["sha256"][name]:
            raise ValueError(f"Unexpected tokenizer file: {name}")
    return AutoTokenizer.from_pretrained(folder, local_files_only=True)


def apply_lengths(tokenizer, rows):
    """Measure the complete, untruncated Qwen chat for every candidate."""
    messages = [
        [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": answer}]
        for row in rows
        for answer in row["chosen"] + row["rejected"]
    ]
    texts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    start = 0
    for row in rows:
        end = start + len(row["chosen"]) + len(row["rejected"])
        sequences = ids[start:end]
        row["tokens"] = list(map(len, sequences))
        row["collapsed"] = len(set(map(tuple, sequences))) < len(sequences)
        start = end


def pool_name(row):
    if row["pool"] != "tulu_general":
        return row["pool"]
    if MATH.search(row["prompt"]) and re.search(r"\d", row["prompt"]):
        return "tulu_math"
    if QUESTION.search(row["prompt"]):
        return "tulu_questions"
    return None


def index_pairs(stream, conflicts):
    """Store byte offsets so shuffling does not require the full corpus in RAM."""
    pools = defaultdict(list)
    offset = 0
    for line in stream:
        row = json.loads(line)
        name = pool_name(row)
        if name and row["prompt_id"] not in conflicts:
            pools[name].append(offset)
        offset += len(line)
    return pools


CHAT_MARKER = re.compile(r"\[/?(?:ASSIST|INST|USER|SYS|ASSISTANT)\]|<\|[^>\n]*\|>", re.IGNORECASE)


def checked_batch(stream, offsets, tokenizer, stats, benchmark):
    rows = []
    for offset in offsets:
        stream.seek(offset)
        row = json.loads(stream.readline())
        texts = row["chosen"] + row["rejected"]
        if any(CHAT_MARKER.search(text) for text in [row["prompt"], *texts]):
            stats["chat_marker"] += 1
            continue
        if any(
            span in benchmark.fragments[8] for text in texts for span in windows(words(text), 8)
        ):
            stats["answer_fragment"] += 1
            continue
        if any(text.rstrip().endswith((",", ":", " and", " the")) for text in texts):
            stats["possible_cutoff"] += 1
            continue
        correct, errors = arithmetic_checks(row["chosen"][0])
        if errors:
            stats["arithmetic_error"] += 1
            continue
        row["checked_equations"] = correct
        rows.append(row)
    if rows:
        apply_lengths(tokenizer, rows)
    for row in rows:
        if row.pop("collapsed"):
            stats["identical_after_template"] += 1
        elif max(row["tokens"]) > LIMIT:
            stats["over_limit"] += 1
        else:
            yield row


def sample_public(tokenizer, conflicts, counts):
    rng = Random(SEED)
    similar = SimilarPrompts()
    benchmark = load_benchmark()
    used = set()
    with (WORK / "screened.jsonl").open("rb") as stream:
        pools = index_pairs(stream, conflicts)
        for pool, target in TARGETS.items():
            offsets = pools[pool]
            rng.shuffle(offsets)
            stats = counts[pool]
            stats["pool_size"] = len(offsets)
            selected = []
            for offsets_batch in batched(offsets, 128):
                for row in checked_batch(stream, offsets_batch, tokenizer, stats, benchmark):
                    tokens = words(row["prompt"])
                    if not tokens or row["prompt_id"] in used or similar.matches(tokens):
                        stats["repeat_or_similar"] += 1
                        continue
                    longer = row["tokens"][0] > row["tokens"][1]
                    length_bin = "chosen_longer" if longer else "chosen_shorter_or_equal"
                    # Limit reliance on response length without reversing any labels.
                    if stats[length_bin] >= int(0.65 * target):
                        stats["length_balance"] += 1
                        continue
                    stats[length_bin] += 1
                    used.add(row["prompt_id"])
                    similar.add(tokens)
                    row["pool"] = pool
                    selected.append(row)
                    if len(selected) == target:
                        break
                if len(selected) == target:
                    break
            if not selected:
                raise ValueError(f"No usable examples in {pool}")
            stats["selected"] = len(selected)
            print(pool, dict(stats), flush=True)
            yield from selected


def grouped_split(rows):
    """Keep connected prompts together, even across different public sources."""
    # Hash windows only for lookup. A collision merely puts more rows together.
    owners = {}
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for span in windows(words(row["prompt"]), 18):
            previous = owners.setdefault(hash(span), i)
            parent[root(previous)] = root(i)

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    remaining = Counter({k: round(v / 10) for k, v in Counter(r["pool"] for r in rows).items()})
    ordered = list(groups.values())
    rng = Random(SEED)
    rng.shuffle(ordered)
    # Choose whole clusters first. Singles fill the remaining validation slots.
    ordered.sort(key=lambda group: len(group) == 1)
    for group in ordered:
        counts = Counter(row["pool"] for row in group)
        validate = (len(group) == 1 or rng.random() < 0.1) and counts <= remaining
        if validate:
            remaining.subtract(counts)
        for row in group:
            yield "validation" if validate else "train", row


def original_groups(tokenizer):
    revision = digest(ROOT / "make_ties.py")
    rows = []
    for i, item in enumerate(generate(seed=SEED)):
        rows.append(
            {
                "source": "original",
                "subset": item["family"],
                "revision": revision,
                "origin": f"make_ties.py#{i}",
                "prompt_id": fingerprint(prompt_key(item["prompt"])),
                "pool": "ties",
                "prompt": item["prompt"],
                "chosen": item["valid"],
                "rejected": item["invalid"],
                "label_rule": "checked_group",
                "checked_equations": 0,
            }
        )
    for batch in batched(rows, 128):
        apply_lengths(tokenizer, batch)
        for row in batch:
            if row.pop("collapsed"):
                raise ValueError(row["origin"])
            yield "validation" if row["subset"] == "prices" else "train", row


def verify(splits):
    """Reject any split with repeated IDs, benchmark hits or near copies across splits."""
    benchmark = load_benchmark()
    seen = set()
    validation = SimilarPrompts()
    passages = set()
    for split in ("validation", "train"):
        for row in splits[split]:
            key = fingerprint(prompt_key(row["prompt"]))
            tokens = words(row["prompt"])
            if key != row["prompt_id"] or key in seen or benchmark.reason(row["prompt"]):
                raise ValueError(f"Repeated or unsafe prompt: {row['origin']}")
            if split == "train" and validation.matches(tokens):
                raise ValueError(f"Near match in validation: {row['origin']}")
            spans = {hash(span) for span in windows(tokens, 18)}
            if split == "validation":
                validation.add(tokens)
                passages.update(spans)
            elif not passages.isdisjoint(spans):
                raise ValueError(f"Shared passage in validation: {row['origin']}")
            seen.add(key)
            if max(row["tokens"]) > LIMIT:
                raise ValueError(f"Over token limit: {row['origin']}")


def summary(rows):
    lengths = sorted(n for row in rows for n in row["tokens"])
    return {
        "prompts": len(rows),
        "sources": Counter(row["source"] for row in rows),
        "pools": Counter(row["pool"] for row in rows),
        "rules": Counter(row["label_rule"] for row in rows),
        "checked_steps": sum(row["checked_equations"] for row in rows),
        "total_tokens": sum(lengths),
        "median_tokens": median(lengths),
        "p95_tokens": lengths[int(0.95 * len(lengths))],
        "max_tokens": max(lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-screen", action="store_true", help="Use the existing local screening pass"
    )
    if not parser.parse_args().reuse_screen:
        screen()
    report = json.loads((WORK / "screen.json").read_text())
    tokenizer = load_tokenizer()
    counts = defaultdict(Counter)
    splits = {"train": [], "validation": []}
    public = list(sample_public(tokenizer, set(report["conflicts"]), counts))
    for split, row in grouped_split(public):
        splits[split].append(row)
    for split, row in original_groups(tokenizer):
        splits[split].append(row)
    verify(splits)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report.update(
        seed=SEED,
        token_limit=LIMIT,
        selection=counts,
        benchmark_revision=ASSETS["benchmark"]["revision"],
        tokenizer_revision=ASSETS["1.7B"]["revision"],
    )
    for split, rows in splits.items():
        Random(SEED).shuffle(rows)
        path = OUTPUT / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        report[split] = dict(summary(rows), sha256=digest(path))
        print(split, report[split])
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
