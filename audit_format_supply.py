"""Count possible format contrasts before full filtering. No changes to training sets."""

import json
import re
from collections import Counter

from audit_candidates import candidate_files, extract_prompt
from audit_mix import rows
from audit_phase4b import exclusions
from audit_scale import CACHE, PIN
from prepare import digest
from prompt_screen import Benchmark, load_benchmark
from screen_pairs import SOURCES, WORK, orient
from screen_pairs import rows as source_rows


def passes(prompt, answer):
    """Identify two extra format cues. This does not check the content of either part."""
    m = re.search(
        r"Your response should contain (\d+) paragraphs\. You separate paragraphs using the markdown divider: \* \* \*",
        prompt,
    )
    if m and int(m[1]) > 1:
        parts = re.split(r"(?m)^[ \t]*\* \* \*[ \t]*$", answer.strip())
        return "paragraph", len(parts) == int(m[1]) and all(x.strip() for x in parts)
    if "Responses and only responses should be separated by 6 asterisk symbols: ******" in prompt:
        parts = answer.strip().split("******")
        return "separator", len(parts) == 2 and all(x.strip() for x in parts)
    return None, False


def audit():
    path = WORK / "screened.jsonl"
    if digest(path) != PIN:
        raise ValueError("Changed public cache")
    screen = exclusions()
    benchmark = load_benchmark()
    extra = Benchmark(
        r["prompt"]
        for n in ("phase4b-audit/H.jsonl", "phase4b-audit/I.jsonl", "phase-j/J.jsonl")
        for r in rows(n)
    )
    counts = Counter()
    with path.open() as f:
        for row in map(json.loads, f):
            if row["pool"] == "instructions":
                p = row["prompt"]
                reason = extra.reason(p) or screen.reason(p)
                counts["project_" + reason.removeprefix("benchmark_") if reason else "unused"] += 1
    for path in candidate_files("tulu", SOURCES["tulu"], False):
        for r in source_rows(path):
            if not r["source"].endswith("-if"):
                continue
            p = extract_prompt("tulu", r)
            pair = orient("tulu", r)
            if not p or not pair:
                continue
            rule, good = passes(p, pair[0])
            if not rule:
                continue
            counts[rule + "_detected"] += 1
            if good and not passes(p, pair[1])[1]:
                counts[rule + "_contrast"] += 1
                if not extra.reason(p) and not screen.reason(p) and not benchmark.reason(p):
                    counts[rule + "_prompt_pass"] += 1
    CACHE.mkdir(mode=0o700, exist_ok=True)
    (CACHE / "format.json").write_text(json.dumps(counts, indent=2))
    print(counts)


if __name__ == "__main__":
    audit()
