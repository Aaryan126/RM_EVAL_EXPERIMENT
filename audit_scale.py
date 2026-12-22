"""Measure a possible larger mix without writing a training split or changing the pilot."""

import json
import re
from collections import Counter, defaultdict
from itertools import batched
from random import Random

from audit_candidates import candidate_files, extract_prompt
from audit_mix import rows
from audit_phase4b import exclusions, reject
from build_pilot import LIMIT, apply_lengths, load_tokenizer, verify
from label_checks import checked_instruction
from prepare import ROOT, digest
from prompt_screen import Benchmark, SimilarPrompts, load_benchmark, words
from screen_pairs import MATH, SOURCES, WORK, orient
from screen_pairs import rows as source_rows

CACHE = ROOT / ".work/scale"
SEED = 20261222
PIN = "498ee4975bbc54694d768ba3c291e729adf73716e468111a85ca75f841a770a3"
FACT = re.compile(
    r"^(?:(?:please |can you |could you )?(?:who|when|where|what|which)\b|(?:define|describe|explain|tell me about)\b)",
    re.IGNORECASE,
)
OPEN = re.compile(
    r"\b(?:you|your|me|my|i|write|create|suggest|recommend|opinion|best|should|would|could|imagine|story|list|example|examples|ideas|code|python|javascript|fictional|poem|ways|tips)\b",
    re.IGNORECASE,
)


def skill(prompt):
    if MATH.search(prompt) and re.search(r"\d", prompt):
        return "math"
    if FACT.match(prompt.strip()) and not OPEN.search(prompt) and 4 <= len(words(prompt)) <= 45:
        return "knowledge"
    return "general"


def inventory():
    path = WORK / "screened.jsonl"
    if digest(path) != PIN:
        raise ValueError("Changed public cache. Rebuild with screen_pairs.py.")
    extra = []
    for name in ("phase4b-audit/H.jsonl", "phase4b-audit/I.jsonl", "phase-j/J.jsonl"):
        extra.extend(r["prompt"] for r in rows(name))
    past = Benchmark(extra)
    screen = exclusions()
    benchmark = load_benchmark()
    seen = SimilarPrompts()
    indexed = defaultdict(list)
    counts = defaultdict(Counter)
    with path.open("rb") as src:
        pos = 0
        for line in src:
            r = json.loads(line)
            pool = r["pool"]
            if pool == "tulu_general":
                pool = "tulu_" + skill(r["prompt"])
            elif pool == "magpie":
                pool = "magpie_" + skill(r["prompt"])
            if not pool.startswith("human_"):
                indexed[pool].append(pos)
            pos += len(line)
        rng = Random(SEED)
        with (CACHE / "candidates.jsonl").open("w") as out:
            for pool in [
                "instructions",
                "human",
                "wildguard",
                "offsetbias",
                "magpie_knowledge",
                "tulu_knowledge",
                "magpie_math",
                "tulu_math",
                "magpie_general",
                "tulu_general",
            ]:
                offsets = indexed[pool]
                rng.shuffle(offsets)
                stats = counts[pool]
                stats["pool"] = 910 if pool == "human" else len(offsets)
                if pool == "human":
                    stream = rows("phase4b-audit/eligible-H.jsonl")
                else:
                    stream = (read_at(src, n) for n in offsets)
                for r in stream:
                    stats["examined"] += 1
                    p = r["prompt"]
                    if past.reason(p) or screen.reason(p):
                        stats["overlap"] += 1
                        continue
                    tokens = words(p)
                    if seen.matches(tokens):
                        stats["similar"] += 1
                        continue
                    reason = reject(r, screen, benchmark)
                    if reason:
                        stats[reason] += 1
                        continue
                    if (
                        pool == "instructions"
                        and checked_instruction(p, r["chosen"][0], r["rejected"][0])
                        != r["label_rule"]
                    ):
                        raise ValueError(f"Rule mismatch {r['origin']}")
                    seen.add(tokens)
                    stats["passed"] += 1
                    r["category"] = pool
                    print(json.dumps(r, ensure_ascii=False), file=out)
                    if stats["passed"] >= {
                        "tulu_general": 5500,
                        "magpie_general": 6500,
                        "tulu_math": 4500,
                        "magpie_math": 3500,
                        "tulu_knowledge": 6500,
                    }.get(pool, 10000):
                        break
                out.flush()
                print(pool, stats, flush=True)
    (CACHE / "counts.json").write_text(json.dumps(counts, indent=2))


def read_at(src, n):
    src.seek(n)
    return json.loads(src.readline())


def measure():
    tokenizer = load_tokenizer()
    counts = Counter()
    with (CACHE / "candidates.jsonl").open() as src, (CACHE / "eligible.jsonl").open("w") as out:
        for batch in batched(map(json.loads, src), 128):
            apply_lengths(tokenizer, batch)
            for r in batch:
                if not r.pop("collapsed") and max(r["tokens"]) <= LIMIT:
                    counts[r["category"]] += 1
                    print(json.dumps(r, ensure_ascii=False), file=out)
    print(counts)


TARGETS = {
    "human": 200,
    "wildguard": 1800,
    "offsetbias": 2400,
    "magpie_knowledge": 1100,
    "tulu_knowledge": 3200,
    "magpie_math": 1000,
    "tulu_math": 2500,
    "magpie_general": 2700,
    "tulu_general": 3000,
}
EXCLUDE = re.compile(
    r"[\\$=^{}<>]|\b(?:creative|survey|questions to ask|write|strategies|suggestions|sum|value|number|equation|scenario|probability|calculate|compute|solve|integer|polynomial|function|triangle|fraction|variable|area|angle)\b",
    re.IGNORECASE,
)


def choose(stream, targets):
    selected = []
    sizes = Counter()
    directions = Counter()
    for r in stream:
        pool = r["category"]
        if sizes[pool] >= targets.get(pool, 0):
            continue
        if pool.endswith("knowledge") and EXCLUDE.search(r["prompt"]):
            continue
        a, b = r["tokens"]
        key = (pool, a > b)
        if directions[key] >= int(0.65 * targets[pool]):
            continue
        directions[key] += 1
        sizes[pool] += 1
        selected.append(r)
    if sizes != Counter(targets):
        raise ValueError(f"Insufficient candidates: {Counter(targets) - sizes}")
    return selected


def verify_sources(selected):
    by_source = defaultdict(dict)
    for r in selected:
        records = by_source[r["source"]]
        if r["origin"] in records:
            raise ValueError(f"Duplicate {r['origin']}")
        records[r["origin"]] = r
    for name, records in by_source.items():
        spec = SOURCES[name]
        for path in candidate_files(name, spec, False):
            for n, item in enumerate(source_rows(path)):
                r = records.pop(f"{path.name}#{n}", None)
                if r is not None and (
                    r["revision"] != spec["revision"]
                    or extract_prompt(name, item) != r["prompt"]
                    or item.get("source", item.get("domain")) != r["subset"]
                    or orient(name, item) != (r["chosen"][0], r["rejected"][0])
                ):
                    raise ValueError(f"Changed source {name} {r['origin']}")
        if records:
            raise ValueError(f"Missing source rows in {name}")


def summarize():
    path = CACHE / "eligible.jsonl"
    if digest(path) != "7627e08aaf68c990cf71d231a226e36fc9fbb35fdd828f9608aab09e6c36bd59":
        raise ValueError("Changed scale audit cache")
    with path.open() as f:
        candidates = list(map(json.loads, f))
    # The HelpSteer3 cache groups domains. Shuffle before applying direction limits.
    Random(SEED).shuffle(candidates)
    additions = choose(candidates, TARGETS)
    base = list(rows("pilot/train.jsonl"))
    combined = base + additions
    print(len(combined), Counter(r["source"] for r in combined), flush=True)
    verify_sources(additions)
    verify({"train": combined, "validation": list(rows("pilot/validation.jsonl"))})
    available = Counter(r["category"] for r in candidates)
    total = sum(sum(r["tokens"]) for r in combined)
    pairs = [r for r in combined if len(r["tokens"]) == 2]
    counts = Counter()
    for r in pairs:
        a, b = r["tokens"]
        counts["longer" if a > b else "shorter" if a < b else "equal"] += 1
        gap = abs(a - b)
        counts["under50" if gap < 50 else "50-149" if gap < 150 else "150+"] += 1
    filters = json.loads((CACHE / "counts.json").read_text())
    filters["human"]["pool"] = filters["human"]["examined"]
    stats = {
        "status": "proposal",
        "seed": SEED,
        "screen": PIN,
        "eligible_sha256": digest(path),
        "filters": filters,
        "eligible": available,
        "selected": TARGETS,
        "sources": Counter(r["source"] for r in combined),
        "lengths": counts,
        "tokens": total,
        "prompts": len(combined),
        "updates": (len(combined) + 31) // 32,
        "added_subsets": Counter(r["subset"] for r in additions),
        "addition_ids": [r["prompt_id"] for r in additions],
    }
    print({k: v for k, v in stats.items() if k not in ("filters", "addition_ids")})
    (CACHE / "report.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    CACHE.mkdir(mode=0o700, exist_ok=True)
    inventory()
    measure()
    summarize()
