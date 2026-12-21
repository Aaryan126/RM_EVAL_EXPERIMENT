"""Read-only checks to guide the next data and loss experiments."""
from collections import Counter, defaultdict
import hashlib
import json
from statistics import mean
from zipfile import ZipFile

from audit_candidates import candidate_files, prompt_key, read_rows
from prepare import ROOT, digest
from prompt_screen import load_benchmark


def pair_wins(folder, valid_hash):
    runs = {}
    for name, keys in (("qwen17-ab", ["A"]), ("qwen17-c", ["C"]),
                       ("ranks-43-44", ["43/A", "43/C", "44/A", "44/C"])):
        with ZipFile(folder / f"{name}.zip") as archive:
            for key in keys:
                meta = json.loads(archive.read(f"{key}/metrics.json"))
                if meta["config"]["validation_sha256"] != valid_hash:
                    raise ValueError(f"{key}: validation split changed")
                data = archive.read(f"{key}/scores.jsonl")
                if hashlib.sha256(data).hexdigest() != meta["files"]["scores.jsonl"]:
                    raise ValueError(f"{key}: changed predictions")
                rows = map(json.loads, data.splitlines())
                runs[key] = {r["id"]: r["chosen"][0] > r["rejected"][0]
                             for r in rows if len(r["chosen"]) == 1}
    return runs


def summarize(rows, runs):
    ids = {r["prompt_id"] for r in rows if r["pool"] != "ties"}
    if any(set(scores) != ids for scores in runs.values()):
        raise ValueError("Unmatched validation prompts")
    groups = defaultdict(list)
    for r in rows:
        if r["pool"] == "ties":
            continue
        a, b = r["tokens"]
        size = "longer" if a > b else "shorter" if a < b else "equal"
        key = r["prompt_id"]
        for pool in ["all", r["pool"]]:
            groups[pool, size].append(key)
        if r["pool"] == "instructions":
            groups["rule", r["label_rule"]].append(key)
    for group, keys in sorted(groups.items()):
        accuracy = [mean(scores[k] for key, scores in runs.items() if key.endswith(arm) for k in keys)
                    for arm in ("A", "C")]
        print(*group, len(keys), *(round(100 * x, 2) for x in accuracy))


def human_strength(train_rows):
    """Recover the original rating before considering loss weights."""
    spec = json.loads((ROOT / "candidates.json").read_text())["helpsteer3"]
    strengths = Counter()
    for path in candidate_files("helpsteer3", spec, False):
        for index, row in enumerate(read_rows(path)):
            origin = f"{path.name}#{index}"
            if origin in train_rows:
                rating = row["overall_preference"]
                if rating not in (-3, -2, 2, 3):
                    raise ValueError(f"Unexpected preference strength at {origin}")
                strengths[abs(rating)] += 1
    if strengths.total() != len(train_rows):
        raise ValueError("Incomplete HelpSteer3 match")
    return strengths


def human_candidates(excluded):
    spec = json.loads((ROOT / "candidates.json").read_text())["helpsteer2"]
    groups = defaultdict(list)
    for file in candidate_files("helpsteer2", spec, False):
        for row in read_rows(file):
            groups[prompt_key(row["prompt"])].append(row)
    screen = load_benchmark()
    counts = Counter()
    for key, rows in groups.items():
        if len(rows) != 2 or key in excluded or screen.reason(rows[0]["prompt"]):
            continue
        if prompt_key(rows[0]["response"]) == prompt_key(rows[1]["response"]):
            continue
        counts["two_distinct"] += 1
        low, high = sorted(rows, key=lambda row: row["correctness"])
        if high["correctness"] == 4 and low["correctness"] <= 2:
            counts["clear_correctness"] += 1
            if high["helpfulness"] > low["helpfulness"]:
                counts["also_more_helpful"] += 1
    return counts


if __name__ == "__main__":
    pilot = ROOT / "data/pilot"
    validation = pilot / "validation.jsonl"
    runs = pair_wins(ROOT / "results/soc", digest(validation))
    with validation.open() as stream:
        rows = list(map(json.loads, stream))
    summarize(rows, runs)
    excluded = {prompt_key(r["prompt"]) for r in rows}
    with (pilot / "train.jsonl").open() as stream:
        rules = Counter()
        checked_math = 0
        origins = set()
        math_lengths = Counter()
        for r in map(json.loads, stream):
            excluded.add(prompt_key(r["prompt"]))
            if r["source"] == "helpsteer3":
                origins.add(r["origin"])
            if r["pool"] == "tulu_math":
                a, b = r["tokens"]
                math_lengths["longer" if a > b else "shorter" if a < b else "equal"] += 1
            if r["pool"] == "instructions":
                rules[r["label_rule"]] += 1
            if r["pool"] == "tulu_math" and r["checked_equations"]:
                checked_math += 1
    with (ROOT / "data/ties-v1/pairs.jsonl").open() as stream:
        excluded.update(prompt_key(r[k]) for r in map(json.loads, stream) for k in ("ref", "tied"))
    print("Tulu math length counts", math_lengths)
    print("HelpSteer3 train strengths", human_strength(origins))
    print("Training rules", rules, "Math rows with an equation check", checked_math)
    print("HelpSteer2 preliminary counts", human_candidates(excluded))
