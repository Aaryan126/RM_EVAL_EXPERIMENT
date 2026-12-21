"""Prepare matched additions for review. Never change the pilot or upload data."""

import json
import re
from collections import Counter, defaultdict
from itertools import batched

from audit_candidates import candidate_files, extract_prompt, prompt_key
from audit_mix import rows
from build_human import DATA, PREF, topic
from build_pilot import CHAT_MARKER, LIMIT, apply_lengths, load_tokenizer
from label_checks import arithmetic_checks, checked_instruction
from prepare import ROOT, digest
from prompt_screen import Benchmark, SimilarPrompts, load_benchmark, windows, words
from screen_pairs import SOURCES, broken, fingerprint, orient
from screen_pairs import rows as source_rows

OUT = ROOT / "data/phase4b-audit"
AI = {"allenai/tulu-3-ultrafeedback-cleaned-on-policy-8b", "allenai/tulu-3-sft-reused-if"}
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.\w+|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b")


def exclusions():
    audit = json.loads((DATA / "audit.json").read_text())
    prompts = set()
    for name, expected in audit["screened"].items():
        if digest(ROOT / "data" / name) != expected:
            raise ValueError(f"Changed split {name}")
        for row in rows(name):
            if "prompt" in row:
                prompts.add(row["prompt"])
            elif "prompts" in row:
                prompts.update(row["prompts"])
            else:
                prompts.update([row["ref"], row["tied"]])
    spec = SOURCES["helpsteer2"]
    paths = list(candidate_files("helpsteer2", spec, False))
    for name, sha in spec["validation_only"].items():
        path = ROOT / "data/candidates/helpsteer2" / name
        if not path.exists():
            path = PREF
        if digest(path) != sha:
            raise ValueError(f"Changed preference file {path}")
        paths.append(path)
    for path in paths:
        prompts.update(r["prompt"] for r in source_rows(path))
    return Benchmark(prompts)


def unique_pairs(source, counts):
    # Reject repeated prompts even if the published winners agree.
    unique = {}
    for path in candidate_files(source, SOURCES[source], False):
        for i, r in enumerate(source_rows(path)):
            if source == "tulu" and r["source"] not in AI:
                continue
            p = extract_prompt(source, r)
            if not p:
                continue
            counts["in scope"] += 1
            key = fingerprint(prompt_key(p))
            if key in unique:
                unique[key] = None
                continue
            pair = orient(source, r)
            unique[key] = None
            if not pair:
                continue
            subset = r.get("source", r.get("domain"))
            rule = "human_strong" if source == "helpsteer3" else "published"
            if subset.endswith("-if"):
                rule = checked_instruction(p, *pair)
                if not rule:
                    continue
            unique[key] = {
                "source": source,
                "revision": SOURCES[source]["revision"],
                "origin": f"{path.name}#{i}",
                "subset": subset,
                "label_rule": rule,
                "prompt_id": key,
                "prompt": p,
                "chosen": [pair[0]],
                "rejected": [pair[1]],
            }
    for row in unique.values():
        if row:
            counts["unique qualifying"] += 1
            yield row


def reject(row, screen, benchmark):
    p, a, b = row["prompt"], row["chosen"][0], row["rejected"][0]
    if len(words(p)) < 3 or any(
        broken(x)
        or len(x) > 16000
        or CHAT_MARKER.search(x)
        or "<extra_id_" in x
        or CONTACT.search(x)
        for x in (p, a, b)
    ):
        return "text"
    if prompt_key(a) == prompt_key(b) or any(
        x.rstrip().endswith((",", ":", " and", " the")) for x in (a, b)
    ):
        return "equal or cutoff"
    if benchmark.reason(p) or any(
        span in benchmark.fragments[8] for x in (a, b) for span in windows(words(x), 8)
    ):
        return "benchmark"
    if screen.reason(p):
        return "project or HelpSteer2"
    if arithmetic_checks(a)[1]:
        return "arithmetic"
    return None


def collect():
    screen, benchmark = exclusions(), load_benchmark()
    tokenizer = load_tokenizer()
    seen = SimilarPrompts()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    all_counts = {}
    for arm, source in [("H", "helpsteer3"), ("I", "tulu")]:
        counts = Counter()
        with (OUT / f"eligible-{arm}.jsonl").open("w") as f:
            for batch in batched(unique_pairs(source, counts), 64):
                clean = []
                for row in batch:
                    reason = reject(row, screen, benchmark)
                    if reason:
                        counts[reason] += 1
                    else:
                        clean.append(row)
                if not clean:
                    continue
                apply_lengths(tokenizer, clean)
                for row in clean:
                    a, b = row["tokens"]
                    tokens = words(row["prompt"])
                    if row.pop("collapsed") or max(a, b) > LIMIT or a == b:
                        counts["length or collapsed"] += 1
                    elif seen.matches(tokens):
                        counts["similar"] += 1
                    else:
                        seen.add(tokens)
                        counts["eligible"] += 1
                        print(json.dumps(row, ensure_ascii=False), file=f)
        all_counts[arm] = counts
        print(arm, counts, flush=True)
    (OUT / "counts.json").write_text(json.dumps(all_counts, indent=2))


CODE = re.compile(
    r"\b(?:python|javascript|java|html|css|sql|programming|code|csharp|typescript|react|cpp)\b",
    re.IGNORECASE,
)
CONSTRAINT = re.compile(
    r"\b(?:exactly|at least|at most|no more than|only|without|must|json|format|"
    r"bullet points?|\d+ (?:words?|lines?|sentences?|paragraphs?|examples?))\b",
    re.IGNORECASE,
)


def subject(prompt):
    if CODE.search(prompt):
        return "code"
    category = topic(prompt)
    if category != "other":
        return category
    if re.search(
        r"\b(?:essay|dialogue|fiction|lyrics|storyline|character|characters|script|novel|scene|roleplay|poetry|song)\b",
        prompt,
        re.IGNORECASE,
    ):
        return "creative"
    if re.search(
        r"\b(?:how to|how do|how can|tips|advice|suggest|recommend|steps)\b", prompt, re.IGNORECASE
    ):
        return "guidance"
    if re.search(
        r"\b(?:who|where|when|which|history|tell me about|overview|facts?|sources|references)\b",
        prompt,
        re.IGNORECASE,
    ):
        return "information"
    return category


def strata(row):
    a, b = row["tokens"]
    gap = abs(a - b)
    band = "<50" if gap < 50 else "50–149" if gap < 150 else "150+"
    return (
        "longer" if a > b else "shorter",
        band,
        subject(row["prompt"]),
        bool(CONSTRAINT.search(row["prompt"])),
    )


def distances(h, i):
    a, b = h["tokens"]
    x, y = i["tokens"]
    return abs(a + b - x - y), abs((a - b) - (x - y))


def match(human, ai, limit=300):
    """Greedy one-to-one matching. Use close pairs first within each direction."""
    index = defaultdict(list)
    for row in ai:
        index[strata(row)].append(row)
    sizes = {r["prompt_id"]: len(words(r["prompt"])) for r in human + ai}
    pairs = defaultdict(list)
    for h in sorted(human, key=lambda r: r["prompt_id"]):
        direction, band, category, constrained = strata(h)
        candidates = index[direction, band, category, constrained]
        choices = []
        for j, i in enumerate(candidates):
            total, gap = distances(h, i)
            if total <= 0.10 * sum(h["tokens"]) and gap <= 30:
                prompt_gap = abs(sizes[h["prompt_id"]] - sizes[i["prompt_id"]])
                if prompt_gap <= max(20, 0.35 * sizes[h["prompt_id"]]):
                    choices.append((total + 2 * gap + 2 * prompt_gap, j))
        if choices:
            cost, j = min(choices)
            # Keep scarce explicit requirements, then close-length and information prompts.
            priority = (not constrained, band != "<50", category != "information")
            pairs[direction].append((priority, cost, h, candidates.pop(j)))
    n = min(limit, len(pairs["shorter"]), len(pairs["longer"]))
    selected = []
    for group in pairs.values():
        group.sort(key=lambda x: x[:2])
        selected.extend((h, i) for _, _, h, i in group[:n])
    return selected, {k: len(v) for k, v in pairs.items()}


def summarize():
    pools = [list(rows(f"phase4b-audit/eligible-{arm}.jsonl")) for arm in "HI"]
    selected, available = match(*pools)
    if not selected:
        raise ValueError("No balanced matches")
    ids = [r["prompt_id"] for pair in selected for r in pair]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate matched prompt")
    report = {
        "filters": json.loads((OUT / "counts.json").read_text()),
        "available": available,
        "per_arm": len(selected),
        "sources": {s: SOURCES[s] for s in ("helpsteer3", "tulu", "helpsteer2")},
        "screened": json.loads((DATA / "audit.json").read_text())["screened"],
    }
    for arm, group in zip("HI", zip(*selected), strict=True):
        path = OUT / f"{arm}.jsonl"
        with path.open("w") as f:
            for row in group:
                print(json.dumps(row, ensure_ascii=False), file=f)
        report[arm] = {
            "sha256": digest(path),
            "tokens": sum(sum(r["tokens"]) for r in group),
            "by_source": Counter(r["subset"] for r in group),
            "by_topic": Counter(strata(r)[2] for r in group),
            "by_gap": Counter(" ".join(strata(r)[:2]) for r in group),
            "constraint_cues": sum(strata(r)[3] for r in group),
            "prompt_words": sum(len(words(r["prompt"])) for r in group),
            "by_rule": Counter(r["label_rule"] for r in group),
        }
    for name, values in zip(
        ("total", "gap"), zip(*(distances(h, i) for h, i in selected)), strict=True
    ):
        report[name] = {"mean_absolute_difference": sum(values) / len(values), "max": max(values)}
    if abs(report["H"]["tokens"] - report["I"]["tokens"]) > 0.01 * report["H"]["tokens"]:
        raise ValueError("Matched token budgets differ by more than 1%")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k not in ("sources", "screened")})


if __name__ == "__main__":
    collect()
    summarize()
