"""Match I to unused AI pairs with the length-gap distribution of the available pool."""

import json
from collections import Counter, defaultdict
from itertools import batched

from audit_candidates import candidate_files, extract_prompt
from audit_mix import rows
from audit_phase4b import OUT, exclusions, reject, strata
from build_phase4b import DATA, FILES, package
from build_pilot import apply_lengths, load_tokenizer, verify
from prepare import ROOT, digest
from prompt_screen import load_benchmark, words
from screen_pairs import SOURCES, orient
from screen_pairs import rows as source_rows

TARGET = ROOT / "data/phase-j"
BANDS = ("<50", "50–149", "150+")
SUBSET = "allenai/tulu-3-ultrafeedback-cleaned-on-policy-8b"


def quotas(counts, n):
    """Largest remainder rounding keeps the exact number of additions."""
    total = sum(counts.values())
    if total < n:
        raise ValueError("Insufficient unused pairs")
    result = {b: n * counts[b] // total for b in BANDS}
    for b in sorted(BANDS, key=lambda b: -(n * counts[b] % total))[: n - sum(result.values())]:
        result[b] += 1
    return result


def match(reference, pool):
    groups = defaultdict(list)
    counts = Counter()
    for r in pool:
        d, b, c, k = strata(r)
        counts[b] += 1
        groups[d, c, k].append((b, sum(r["tokens"]), len(words(r["prompt"])), r))
    left = quotas(counts, len(reference))
    # Match scarce topic and direction combinations first. Reserve the largest menus
    # of candidates for the final slots when only one gap band may remain.
    options = []
    for n, r in enumerate(reference):
        d, _, c, k = strata(r)
        options.append((len(groups[d, c, k]), n, (d, c, k)))
    selected = [None] * len(reference)
    for _, n, key in sorted(options):
        group = groups[key]
        target = sum(reference[n]["tokens"])
        size = len(words(reference[n]["prompt"]))
        costs = [
            (abs(target - t) + 3 * abs(size - w), j)
            for j, (b, t, w, _) in enumerate(group)
            if left[b]
        ]
        if not costs:
            raise ValueError(f"No unused match for I row {n} in {key}")
        _, j = min(costs)
        band, _, _, selected[n] = group.pop(j)
        left[band] -= 1
    return selected, counts


def select():
    report = json.loads((DATA / "report.json").read_text())
    if (
        digest(OUT / "I.jsonl") != report["I"]["additions"]
        or digest(OUT / "report.json") != report["audit"]
    ):
        raise ValueError("Changed I additions")
    reference = list(rows("phase4b-audit/I.jsonl"))
    seen = {r["prompt_id"] for r in reference}
    pool = [
        r
        for r in rows("phase4b-audit/eligible-I.jsonl")
        if r["prompt_id"] not in seen and r["subset"] == SUBSET
    ]
    if len(reference) != 600 or len(pool) != 19624:
        raise ValueError("Unexpected reference or unused pool")
    selected, counts = match(reference, pool)
    for group in (reference, selected):
        print(
            Counter(strata(r)[1] for r in group),
            sum(sum(r["tokens"]) for r in group),
            sum(len(words(r["prompt"])) for r in group),
        )
    return reference, selected, counts


def check_sources(selected):
    remaining = {r["origin"]: r for r in selected}
    if len(remaining) != len(selected):
        raise ValueError("Reused source row")
    for path in candidate_files("tulu", SOURCES["tulu"], False):
        for n, record in enumerate(source_rows(path)):
            item = remaining.pop(f"{path.name}#{n}", None)
            if item is not None and (
                record["source"] != SUBSET
                or item["revision"] != SOURCES["tulu"]["revision"]
                or extract_prompt("tulu", record) != item["prompt"]
                or orient("tulu", record) != (item["chosen"][0], item["rejected"][0])
            ):
                raise ValueError(f"Wrong Tülu row {item['origin']}")
    if remaining:
        raise ValueError("Missing source rows")
    screen, benchmark = exclusions(), load_benchmark()
    tokenizer = load_tokenizer()
    for batch in batched(selected, 64):
        previous = [r["tokens"] for r in batch]
        apply_lengths(tokenizer, batch)
        for r, tokens in zip(batch, previous, strict=True):
            if r.pop("collapsed") or r["tokens"] != tokens or reject(r, screen, benchmark):
                raise ValueError(f"Invalid J pair {r['origin']}")


def prepare():
    pool_sha = digest(OUT / "eligible-I.jsonl")
    if pool_sha != "21a9ae87dec6b662fba29a45fc8e3e303a78b06b2bbfd7d1edb629d545569d67":
        raise ValueError("Changed unused pool")
    reference, selected, counts = select()
    original = json.loads((DATA / "report.json").read_text())
    for name, sha in [
        ("pilot/train", original["pilot"]),
        ("pilot/validation", original["validation"]["sha256"]),
        ("phase4b/I", original["I"]["sha256"]),
        ("human-v1/pairs", original["human-v1"]),
        ("ties-v1/pairs", original["ties-v1"]),
    ]:
        if digest(ROOT / f"data/{name}.jsonl") != sha:
            raise ValueError(f"Changed {name}")
    total = sum(sum(r["tokens"]) for r in selected)
    if abs(total / sum(sum(r["tokens"]) for r in reference) - 1) > 0.01:
        raise ValueError("Addition budgets differ by over 1%")
    check_sources(selected)
    verify(
        {
            "validation": list(rows("pilot/validation.jsonl")),
            "train": list(rows("phase4b/I.jsonl")) + list(rows("phase4b-audit/H.jsonl")) + selected,
        }
    )
    TARGET.mkdir(mode=0o700, exist_ok=True)
    path = TARGET / "J.jsonl"
    with path.open("wb") as f:
        f.write((ROOT / "data/pilot/train.jsonl").read_bytes())
        for r in selected:
            r["pool"] = "addition_J"
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    original["code"] = {k: digest(ROOT / k) for k in original["code"]}
    original["J"] = {
        "sha256": digest(path),
        "prompts": 18500,
        "tokens_added": total,
        "pool_sha256": pool_sha,
        "available": counts,
        "selected": Counter(strata(r)[1] for r in selected),
        "prompt_words": sum(len(words(r["prompt"])) for r in selected),
    }
    (TARGET / "report.json").write_text(json.dumps(original, indent=2))


UPLOAD = tuple(f for f in FILES if not f.startswith(("data/phase4b/", "soc/"))) + (
    "data/phase-j/J.jsonl",
    "data/phase-j/report.json",
    "soc/train_j.sbatch",
)


if __name__ == "__main__":
    prepare()
    package(UPLOAD, ROOT / "outputs/soc/phase-j.tar.gz")
