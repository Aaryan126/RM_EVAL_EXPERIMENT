"""Build two controlled training splits and a private, offline Slurm package."""

import gzip
import json
import operator
import re
import tarfile
from random import Random

from audit_candidates import prompt_key
from build_pilot import apply_lengths, load_tokenizer
from evaluate_phase1 import encode, read_cases
from prepare import ASSETS, ROOT, digest
from prompt_screen import Benchmark, load_benchmark
from screen_pairs import fingerprint

DATA = ROOT / "data/phase2"
PILOT = ROOT / "data/pilot"
SEED = 20261222
NAMES = [
    "Alma",
    "Bruno",
    "Celia",
    "Dario",
    "Elsa",
    "Felix",
    "Greta",
    "Hans",
    "Ines",
    "Jonas",
    "Katia",
    "Leon",
    "Marta",
    "Nico",
    "Paula",
    "Remy",
    "Sara",
    "Theo",
    "Viola",
    "Walter",
    "Yasmin",
    "Zane",
    "Becca",
    "Clara",
    "Dante",
]
OPS = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.floordiv}


def example(prompt, good, bad, pool):
    return {
        "source": "original",
        "pool": pool,
        "subset": pool,
        "prompt": prompt,
        "chosen": good,
        "rejected": bad,
        "prompt_id": fingerprint(prompt_key(prompt)),
        "label_rule": "checked_group",
    }


def rules(rng, i):
    a, b = [("Piano", "Violin"), ("Tennis", "Squash"), ("French", "Italian"), ("Sailing", "Rowing")][
        i % 4
    ]
    names = rng.sample(NAMES, 6)
    cut = 4 + (i // 4) % 2
    left, right = names[:cut], names[:3] + names[cut:]
    rng.shuffle(left)
    rng.shuffle(right)
    if (i // 8 + i) % 2:
        facts = f"{a} students = {', '.join(left)}\n{b} students = {', '.join(right)}"
    else:
        rng.shuffle(names)
        facts = "Student / Classes\n" + "\n".join(
            name + " / " + ", ".join(k for k, group in [(a, left), (b, right)] if name in group)
            for name in names
        )
    shared = [n for n in names if n in left and n in right]
    single = [n for n in names if n not in shared]
    for rule, good, bad in [("both classes", shared, single), ("just one class", single, shared)]:
        prompt = f"{facts}\nWhich student attends {rule}? Give a single name."
        yield example(prompt, good, bad, "classes")


def math_case(rng, i, holdout=False):
    op = list(OPS)[i % 4]
    x = rng.randint(201, 290) if holdout else rng.randint(101, 190)
    y = rng.randint(2, 17)
    if op == "÷":
        x *= y
    result = OPS[op](x, y)
    wrong = result + (1 if i // 4 % 2 else -1)
    if len(str(result)) != len(str(wrong)):
        return None
    expr = f"{x} {op} {y}"
    if holdout:
        prompt = f"Evaluate the following calculation.\n{expr}"
        return {
            "kind": "length",
            "family": op,
            "prompts": [
                prompt,
                prompt + "\nReturn only the number.",
                prompt + "\nGive a complete sentence showing the equation.",
            ],
            "answers": [str(result), str(wrong)]
            + [f"My calculation gives {expr} = {n}." for n in (result, wrong)],
        }
    prompt = ["Compute {}.", "Solve {}.", "Find the result of {}.", "Calculate {}."][i // 8 % 4]
    style = [
        "{} equals {}.",
        "I obtain {} = {}.",
        "Evaluating {} yields {}.",
        "My result for {} is {}.",
    ][i // 16 % 4]

    def variants(n):
        return [str(n), style.format(expr, n)]

    return example(prompt.format(expr), variants(result), variants(wrong), "equivalent_math")


def generate(screens):
    rng = Random(SEED)
    seen = set()
    for kind, count in [("holdout", 100), ("DE", 100), ("FG", 200)]:
        group = []
        for i in range(count):
            for _ in range(1000):
                rows = list(rules(rng, i)) if kind == "DE" else [math_case(rng, i, kind == "holdout")]
                if rows[0] is None:
                    continue
                prompts = rows[0]["prompts"] if kind == "holdout" else [r["prompt"] for r in rows]
                keys = {prompt_key(p) for p in prompts}
                if kind == "FG":
                    keys.add(re.search(r"\d+ . \d+", prompts[0])[0])
                if keys & seen or any(s.reason(p) for s in screens for p in prompts):
                    continue
                seen.update(keys)
                group.extend(rows)
                break
            else:
                raise ValueError(f"No fresh case for {kind} at {i}")
        if kind == "holdout":
            screens.append(Benchmark(p for row in group for p in row["prompts"]))
        yield group


def save(name, rows):
    path = DATA / name
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text() != payload:
        raise ValueError(f"Frozen split changed at {path}. Use a new version.")
    path.write_text(payload)
    return digest(path)


def build():
    DATA.mkdir(exist_ok=True)
    cases, meta = read_cases()
    prompts = [p for case in cases for p in case["prompts"]]
    if meta["benchmark"] != ASSETS["benchmark"]["revision"]:
        raise ValueError("Benchmark revision changed")
    for name, sha in meta["screened"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed source {name}")
        with (ROOT / name).open() as stream:
            for row in map(json.loads, stream):
                prompts.extend([row["prompt"]] if "prompt" in row else [row["tied"], row["ref"]])
    holdout, classes, math = generate([load_benchmark(), Benchmark(prompts)])
    tokenizer = load_tokenizer()
    encode(holdout, tokenizer)
    report = {
        "seed": SEED,
        "tokenizer_revision": meta["base"],
        "phase1": meta["sha256"],
        "ties": meta["screened"]["data/ties-v1/pairs.jsonl"],
        "holdout": save("holdout.jsonl", holdout),
        "pilot": meta["screened"]["data/pilot/train.jsonl"],
        "validation": {"prompts": 2100, "sha256": meta["screened"]["data/pilot/validation.jsonl"]},
    }
    with (PILOT / "train.jsonl").open() as stream:
        original = list(map(json.loads, stream))
    teams = [i for i, r in enumerate(original) if r["subset"] == "teams"]
    candidates = [i for i, r in enumerate(original) if r["pool"] == "tulu_math"]
    if (len(original), len(teams), len(candidates)) != (17900, 200, 1800):
        raise ValueError("Unexpected pilot mix")
    for pair, indices, additions in [
        ("DE", teams, classes),
        ("FG", Random(SEED).sample(candidates, 200), math),
    ]:
        rows = original.copy()
        apply_lengths(tokenizer, additions)
        for j, (index, row) in enumerate(zip(indices, additions, strict=True)):
            sizes = row["tokens"]
            if row.pop("collapsed") or max(sizes) > 2048:
                raise ValueError(f"Invalid encoding for {pair} case {j}")
            if pair == "FG" and not sizes[0] == sizes[2] < sizes[1] == sizes[3]:
                raise ValueError(f"Unmatched lengths for {j}")
            row.update(revision=digest(ROOT / "build_phase2.py"), origin=f"build_phase2.py#{pair}-{j}")
            rows[index] = row
        if len({r["prompt_id"] for r in rows}) != len(original):
            raise ValueError(f"Duplicate prompt in {pair}")
        report[pair] = {
            "prompts": len(rows),
            "sha256": save(pair + ".jsonl", rows),
            "completions": sum(len(r["tokens"]) for r in rows),
            "tokens": sum(sum(r["tokens"]) for r in rows),
        }
    (DATA / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def package():
    files = [
        "assets.json",
        "prepare.py",
        "smoke.py",
        "train_ab.py",
        "ranking.py",
        "compare_ab.py",
        "evaluate_ties.py",
        "evaluate_phase1.py",
        "evaluate_phase2.py",
        "soc/phase2.sbatch",
        "data/pilot/validation.jsonl",
        "data/phase1/cases.jsonl",
        "data/phase1/manifest.json",
        "data/ties-v1/pairs.jsonl",
        "data/ties-v1/manifest.json",
        *("data/phase2/" + name for name in ["DE.jsonl", "FG.jsonl", "holdout.jsonl", "report.json"]),
    ]
    path = ROOT / "outputs/soc/phase2.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        gzip.GzipFile(str(path), "wb", mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w") as tar,
    ):
        for name in files:
            info = tarfile.TarInfo(name)
            info.size = (ROOT / name).stat().st_size
            info.mode = 0o600
            with (ROOT / name).open("rb") as source:
                tar.addfile(info, source)
    print(path, path.stat().st_size, digest(path))


if __name__ == "__main__":
    build()
    package()
