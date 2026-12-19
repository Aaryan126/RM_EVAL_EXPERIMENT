"""Filter the three public training sources. Keep the raw files untouched."""

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from audit_candidates import candidate_files, extract_prompt, prompt_key
from label_checks import checked_instruction
from prepare import ROOT
from prompt_screen import load_benchmark

WORK = ROOT / ".work" / "pilot"
SOURCES = json.loads((ROOT / "candidates.json").read_text())
MATH = re.compile(
    r"\b(?:calculate|compute|equation|algebra|geometry|integer|probability|"
    r"triangle|derivative|integral|percentage|how (?:much|many)|solve for)\b",
    re.IGNORECASE,
)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rows(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["chosen", "rejected", "source"]
        ):
            yield from batch.to_pylist()


def orient(source, row):
    """Use the published preference direction. HelpSteer3 positives favor response 2."""
    if source == "helpsteer3":
        score = row["overall_preference"]
        if score not in (-3, -2, 2, 3):
            return None
        if any(v["score"] * score < 0 for v in row["individual_preference"]):
            return None
        a, b = row["response1"], row["response2"]
        return (b, a) if score > 0 else (a, b)
    a, b = row["chosen"], row["rejected"]
    if (
        len(a) != 2
        or len(b) != 2
        or a[0] != b[0]
        or a[1]["role"] != "assistant"
        or b[1]["role"] != "assistant"
    ):
        return None
    return a[1]["content"], b[1]["content"]


def bucket(source, subset, prompt, a, b):
    if source == "helpsteer3":
        return "human_" + subset, "human_strong"
    if source == "skywork":
        if subset in ("wildguard", "offsetbias"):
            return subset, "published"
        if subset.startswith("magpie"):
            return "magpie", "published"
        return None, "outside_pilot"
    if subset.endswith("-if"):
        rule = checked_instruction(prompt, a, b)
        if not rule:
            return None, "no_verified_contrast"
        return "instructions", rule
    return "tulu_general", "published"


def broken(text):
    return (
        not text.strip()
        or "\ufffd" in text
        or "\x00" in text
        or "<|im_" in text
        or "<|endoftext|>" in text
        or text.count("```") % 2 != 0
    )


def screen():
    WORK.mkdir(parents=True, exist_ok=True)
    benchmark = load_benchmark()
    stats = defaultdict(Counter)
    seen = {}
    conflicts = set()
    with (WORK / "screened.jsonl").open("w", encoding="utf-8") as out:
        for name in ("skywork", "tulu", "helpsteer3"):
            counts = stats[name]
            spec = SOURCES[name]
            for path in candidate_files(name, spec, False):
                for index, row in enumerate(rows(path)):
                    counts["raw"] += 1
                    prompt = extract_prompt(name, row)
                    if not prompt or not prompt.strip():
                        counts["out_of_scope"] += 1
                        continue
                    if broken(prompt) or len(prompt) > 16000:
                        counts["malformed_or_oversize"] += 1
                        continue
                    leak = benchmark.reason(prompt)
                    if leak:
                        counts[leak] += 1
                        continue
                    pair = orient(name, row)
                    if not pair:
                        counts[
                            "weak_or_disputed" if name == "helpsteer3" else "prompt_or_role"
                        ] += 1
                        continue
                    a, b = pair
                    if any(broken(s) for s in pair) or max(map(len, pair)) > 16000:
                        counts["malformed_or_oversize"] += 1
                        continue
                    key = fingerprint(prompt_key(prompt))
                    good, bad = (fingerprint(prompt_key(t)) for t in pair)
                    if good == bad:
                        counts["same_answer"] += 1
                        continue
                    pair_key = (key, min(good, bad), max(good, bad))
                    if pair_key in seen:
                        if seen[pair_key] != good:
                            conflicts.add(key)
                            counts["reversed_pair"] += 1
                        else:
                            counts["duplicate_pair"] += 1
                        continue
                    seen[pair_key] = good
                    subset = row.get("source", row.get("domain"))
                    pool, rule = bucket(name, subset, prompt, a, b)
                    if not pool:
                        counts[rule] += 1
                        continue
                    counts["candidates"] += 1
                    record = {
                        "source": name,
                        "subset": subset,
                        "revision": spec["revision"],
                        "origin": f"{path.name}#{index}",
                        "prompt_id": key,
                        "prompt": prompt,
                        "chosen": [a],
                        "rejected": [b],
                        "pool": pool,
                        "label_rule": rule,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(name, path.name, dict(counts), flush=True)
    (WORK / "screen.json").write_text(
        json.dumps({"stats": stats, "conflicts": sorted(conflicts)}, indent=2)
    )


if __name__ == "__main__":
    screen()
