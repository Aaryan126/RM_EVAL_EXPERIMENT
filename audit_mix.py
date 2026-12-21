"""Measure data provenance, held-out transfer and unused human ratings. Write no datasets."""

import json
from collections import Counter, defaultdict
from itertools import batched

import numpy as np

from audit_candidates import candidate_files, extract_prompt, prompt_key, read_rows
from build_pilot import CHAT_MARKER, LIMIT, apply_lengths, load_tokenizer
from compare_repeat_f import SEEDS, load_seed
from prepare import ROOT, digest
from prompt_screen import Benchmark, SimilarPrompts, load_benchmark, windows, words
from screen_pairs import broken, orient


def rows(name):
    with (ROOT / "data" / name).open() as stream:
        yield from map(json.loads, stream)


def contrast(group):
    """Derive a pair only if both published human rating dimensions agree."""
    if len(group) != 2:
        return None
    low, high = sorted(group, key=lambda row: row["correctness"])
    if (
        high["correctness"] != 4
        or low["correctness"] > 2
        or high["helpfulness"] <= low["helpfulness"]
        or high["prompt"] != low["prompt"]
        or prompt_key(high["response"]) == prompt_key(low["response"])
    ):
        return None
    return {"prompt": high["prompt"], "chosen": [high["response"]], "rejected": [low["response"]]}


def human_pairs(source):
    groups = defaultdict(list)
    spec = json.loads((ROOT / "candidates.json").read_text())[source]
    for path in candidate_files(source, spec, False):
        for item in read_rows(path):
            prompt = extract_prompt(source, item)
            if prompt:
                groups[prompt_key(prompt)].append(item)
    for group in groups.values():
        if source == "helpsteer2":
            row = contrast(group)
            if row:
                yield row
        elif len(group) == 1:
            pair = orient(source, group[0])
            if pair:
                yield {
                    "prompt": extract_prompt(source, group[0]),
                    "chosen": [pair[0]],
                    "rejected": [pair[1]],
                }


def screened_pairs(source, screen, benchmark, counts):
    """Yield unused encoded pairs and record filter counts in the caller’s counter."""
    seen = SimilarPrompts()
    candidates = []
    for row in human_pairs(source):
        counts["rating contrast"] += 1
        prompt = row["prompt"]
        texts = row["chosen"] + row["rejected"]
        if "<extra_id_" in prompt:
            counts["multi-turn marker"] += 1
            continue
        if any(broken(x) or len(x) > 16000 or CHAT_MARKER.search(x) for x in [prompt, *texts]):
            continue
        if prompt_key(texts[0]) == prompt_key(texts[1]):
            continue
        tokens = words(prompt)
        if not tokens or benchmark.reason(prompt) or screen.reason(prompt) or seen.matches(tokens):
            continue
        if any(span in benchmark.fragments[8] for x in texts for span in windows(words(x), 8)):
            continue
        seen.add(tokens)
        candidates.append(row)
    counts["screened"] = len(candidates)
    tokenizer = load_tokenizer()
    for batch in batched(candidates, 64):
        apply_lengths(tokenizer, batch)
        for row in batch:
            a, b = row["tokens"]
            if row["collapsed"] or max(a, b) > LIMIT:
                continue
            counts["eligible"] += 1
            counts["longer" if a > b else "shorter" if a < b else "equal"] += 1
            yield row


def transfer():
    expected = {
        r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
        for r in rows("pilot/validation.jsonl")
    }
    runs = [load_seed(ROOT / "results/soc", s, expected)[0] for s in SEEDS]
    for pools in [
        ("human_general", "human_stem"),
        ("magpie", "wildguard", "offsetbias"),
        ("tulu_math", "tulu_questions"),
        ("instructions",),
    ]:
        scores = np.array([[np.concatenate([run[a][p] for p in pools]) for a in "AF"] for run in runs])
        delta = (scores[:, 1].astype(float) - scores[:, 0]).mean(axis=0)
        levels, counts = np.unique(delta, return_counts=True)
        draws = np.random.default_rng(42).multinomial(len(delta), counts / len(delta), size=10000)
        interval = np.percentile(draws @ levels * 100 / len(delta), [2.5, 97.5])
        print(
            pools,
            len(delta),
            "A/F",
            (scores.mean(axis=(0, 2)) * 100).round(2),
            "net wins",
            np.diff(scores.sum(axis=2), axis=1).ravel(),
            "CI",
            interval.round(2),
        )


def main():
    report = json.loads((ROOT / "data/phase2/report.json").read_text())
    prompts = set()
    for name, sha in [
        ("pilot/train.jsonl", report["pilot"]),
        ("phase2/FG.jsonl", report["FG"]["sha256"]),
        ("phase2/DE.jsonl", report["DE"]["sha256"]),
        ("pilot/validation.jsonl", report["validation"]["sha256"]),
    ]:
        if digest(ROOT / "data" / name) != sha:
            raise ValueError(f"Changed split {name}")
        mix = Counter()
        for r in rows(name):
            prompts.add(r["prompt"])
            mix[r["source"], r["pool"]] += 1
        print(name, mix)
    changes = [
        (a, f)
        for a, f in zip(rows("pilot/train.jsonl"), rows("phase2/FG.jsonl"), strict=True)
        if a["prompt_id"] != f["prompt_id"]
    ]
    print(
        "Replacements",
        len(changes),
        "old/new tokens",
        [sum(sum(r["tokens"]) for r in group) for group in zip(*changes, strict=True)],
    )
    for row in rows("ties-v1/pairs.jsonl"):
        prompts.update([row["tied"], row["ref"]])
    for name in ("phase1/cases.jsonl", "phase2/holdout.jsonl"):
        for row in rows(name):
            prompts.update(row["prompts"])
    transfer()
    screen, benchmark = Benchmark(prompts), load_benchmark()
    for source in ("helpsteer2", "helpsteer3"):
        counts = Counter()
        for _ in screened_pairs(source, screen, benchmark, counts):
            pass
        print(source, "preliminary", counts)


if __name__ == "__main__":
    main()
