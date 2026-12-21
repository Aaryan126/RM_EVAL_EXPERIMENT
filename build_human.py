"""Freeze the Phase 4A human preference diagnostic without changing training data."""

import gzip
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from random import Random
from zipfile import ZipFile

from audit_candidates import candidate_files, prompt_key
from audit_mix import rows, screened_pairs
from prepare import ASSETS, ROOT, digest
from prompt_screen import Benchmark, load_benchmark
from screen_pairs import fingerprint

DATA = ROOT / "data/human-v1"
PREF = ROOT / ".work/hs2-pref.jsonl.gz"
SEED = 20261221


def candidates():
    report = json.loads((ROOT / "data/phase2/report.json").read_text())
    sources = {
        "pilot/train.jsonl": report["pilot"],
        "pilot/validation.jsonl": report["validation"]["sha256"],
        "phase2/DE.jsonl": report["DE"]["sha256"],
        "phase2/FG.jsonl": report["FG"]["sha256"],
        "phase1/cases.jsonl": report["phase1"],
        "ties-v1/pairs.jsonl": report["ties"],
        "phase2/holdout.jsonl": report["holdout"],
    }
    prompts = set()
    for name, sha in sources.items():
        if digest(ROOT / "data" / name) != sha:
            raise ValueError(f"Changed project split {name}")
        for r in rows(name):
            if "prompt" in r:
                prompts.add(r["prompt"])
            elif "prompts" in r:
                prompts.update(r["prompts"])
            else:
                prompts.update([r["tied"], r["ref"]])
    counts = Counter()
    pool = list(screened_pairs("helpsteer2", Benchmark(prompts), load_benchmark(), counts))
    print(counts)
    return pool, sources


def direct_index(records):
    """Require exact prompt and answer identities. The publisher uses positive for response 2."""
    result = {}
    for i, r in enumerate(records):
        if r["split"] != "train":
            continue
        a, b, rating = r["response_1"], r["response_2"], r["preference_strength"]
        if rating not in range(-3, 4):
            raise ValueError(f"Invalid preference at record {i}")
        key = (r["prompt"], *sorted([a, b]))
        if key in result:
            raise ValueError(f"Duplicate preference at record {i}")
        winner = None if rating == 0 else b if rating > 0 else a
        result[key] = (winner, abs(rating), i)
    return result


def topic(prompt):
    """Coarse, overlapping English cues. Use the first match for exploratory summaries."""
    for name, pattern in [
        ("writing", r"rewrite|summarize|summarise|draft|write|email|poem|story|translate|rephrase"),
        ("quantitative", r"calculate|percent|equation|how many|how much|probability|math|solve"),
        ("explanation", r"what|why|explain|describe|compare|define|difference"),
    ]:
        if re.search(r"\b(" + pattern + r")\b", prompt.lower()):
            return name
    return "other"


def select(pool, index, size=500, reserve=100):
    rng = Random(SEED)
    groups, diagnostics = defaultdict(list), []
    counts = Counter()
    for row in pool:
        a, b = row["chosen"][0], row["rejected"][0]
        if len(row["prompt"].split()) < 3 or re.search(
            r"[\w.+-]+@[\w.-]+\.\w+|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", " ".join([row["prompt"], a, b])
        ):
            counts["short or contact"] += 1
            continue
        key = (row["prompt"], *sorted([a, b]))
        pid = fingerprint(prompt_key(row["prompt"]))
        if key not in index:
            counts["unmatched"] += 1
            continue
        winner, strength, line = index[key]
        length = row["tokens"]
        direction = (
            "shorter" if length[0] < length[1] else "longer" if length[0] > length[1] else "equal"
        )
        status = "tie" if winner is None else "agree" if winner == a else "disagree"
        counts[status] += 1
        if status != "agree" or direction == "equal":
            diagnostics.append(
                {"prompt_id": pid, "status": status, "direction": direction, "line": line}
            )
            continue
        groups[direction].append(
            {
                "prompt_id": pid,
                "line": line,
                "direction": direction,
                "strength": strength,
                "topic": topic(row["prompt"]),
                "row": row,
            }
        )
    primary, hidden = [], []
    for direction in ("shorter", "longer"):
        group = groups[direction]
        if len(group) < size + reserve:
            raise ValueError(f"Only {len(group)} {direction} pairs for {size}+{reserve}. {counts}")
        rng.shuffle(group)
        primary.extend(group[:size])
        hidden.extend(group[size : size + reserve])
    rng.shuffle(primary)
    return primary, hidden, diagnostics, counts


def locks():
    from evaluate_human import RUNS

    results = ROOT / "results/soc"
    adapters = {}
    checked = set()
    for key in RUNS:
        seed, arm = key.split("-")
        filename = {
            "42-A": "qwen17-ab",
            "42-C": "qwen17-c",
            "42-F": "phase2-FG",
            "43-F": "repeat-F-43",
            "44-F": "repeat-F-44",
        }.get(key, "ranks-43-44")
        path = results / f"{filename}.zip"
        if path not in checked:
            if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
                raise ValueError(f"Bad checksum for {path}")
            checked.add(path)
        prefix = f"{seed}/{arm}" if filename == "ranks-43-44" else arm
        with ZipFile(path) as archive:
            report = json.loads(archive.read(f"{prefix}/metrics.json"))
            cfg = report["config"]
            if (
                cfg["arm"],
                cfg["seed"],
                cfg["revision"],
                report["updates"],
                report["reload_verified"],
            ) != (arm, int(seed), ASSETS["1.7B"]["revision"], 560, True):
                raise ValueError(f"Unexpected run {key}")
            adapters[key] = {}
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                with archive.open(f"{prefix}/{name}") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                if sha != report["files"][name]:
                    raise ValueError(f"Adapter mismatch for {key}")
                adapters[key][name] = sha
    return adapters


def freeze(folder, name, records):
    path = folder / name
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    if path.exists() and path.read_text() != payload:
        raise ValueError(f"Frozen file changed: {path}. Use a new version.")
    path.write_text(payload)
    return digest(path)


def write_split(folder, pool, sources, index, pref_hash, adapters):
    primary, reserve, diagnostic, counts = select(pool, index)
    rng = Random(SEED + 1)
    pairs, labels = [], []
    for i, case in enumerate(primary):
        row = case.pop("row")
        # The trainer's field names here encode position only. Gold labels stay on the Mac.
        order = rng.randrange(2)
        answers = row["chosen"] + row["rejected"]
        pairs.append(
            {
                "prompt_id": i,
                "pool": "human",
                "origin": f"human-{i}",
                "prompt": row["prompt"],
                "chosen": [answers[order]],
                "rejected": [answers[1 - order]],
                "tokens": row["tokens"][:: 1 - 2 * order],
            }
        )
        labels.append({**case, "winner": order})
    folder.mkdir(parents=True, exist_ok=True)
    sha = freeze(folder, "pairs.jsonl", pairs)
    labels_sha = freeze(folder, "labels.jsonl", labels)
    hidden_sha = freeze(folder, "confirmation.jsonl", reserve)
    freeze(folder, "diagnostics.jsonl", diagnostic)
    manifest = {
        "sha256": sha,
        "prompts": len(pairs),
        "adapters": adapters,
        "base": ASSETS["1.7B"]["revision"],
        "tokens": sum(sum(p["tokens"]) for p in pairs),
        "longest": max(max(p["tokens"]) for p in pairs),
    }
    freeze(folder, "manifest.json", [manifest])
    source = json.loads((ROOT / "candidates.json").read_text())["helpsteer2"]
    freeze(
        folder,
        "audit.json",
        [
            {
                "source": source,
                "split": "train",
                "preference_sha256": pref_hash,
                "seed": SEED,
                "screened": sources,
                "benchmark": ASSETS["benchmark"]["revision"],
                "labels": labels_sha,
                "confirmation": hidden_sha,
                "pairs": sha,
                "counts": counts,
            }
        ],
    )
    print(counts, manifest["prompts"], manifest["tokens"], manifest["longest"])


def package():
    target = ROOT / "outputs/soc/human-v1.tar.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as bundle:
        for name in (
            "assets.json",
            "prepare.py",
            "train_ab.py",
            "smoke.py",
            "ranking.py",
            "evaluate_ties.py",
            "evaluate_human.py",
            "soc/human.sbatch",
            "data/human-v1/pairs.jsonl",
            "data/human-v1/manifest.json",
        ):
            bundle.add(ROOT / name, arcname=name)
    print(target, digest(target))


def build():
    spec = json.loads((ROOT / "candidates.json").read_text())["helpsteer2"]
    if PREF.is_file() and digest(PREF) in spec["validation_only"].values():
        path = PREF
    else:
        (path,) = candidate_files("helpsteer2", {**spec, "sha256": spec["validation_only"]}, True)
    with gzip.open(path, "rt") as stream:
        index = direct_index(map(json.loads, stream))
    pool, sources = candidates()
    write_split(DATA, pool, sources, index, digest(path), locks())
    package()


if __name__ == "__main__":
    build()
