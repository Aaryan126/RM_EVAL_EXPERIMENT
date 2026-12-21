"""Freeze two controlled validation suites and package an offline SoC run."""
import json
import operator
import tarfile
from collections import Counter
from random import Random

from transformers import AutoTokenizer

from audit_candidates import prompt_key
from evaluate_phase1 import DATA, encode
from evaluate_ties import RUNS
from prepare import ASSETS, ROOT, digest
from prompt_screen import Benchmark, load_benchmark

SEED = 20261221
NAMES = ("Alex Blake Chris Drew Erin Finn Grace Hugo Isla Jude Kara Liam Maya Noah Olive "
         "Piper Quinn Rose Seth Tara Vera Will Xena Yara Zara Owen Jade Evan Ivan Luke").split()
SETTINGS = [
    ("Access badges", "Gold", "Silver"),
    ("Workshop attendance", "Design", "Writing"),
    ("Volunteer shifts", "Morning", "Evening"),
    ("Course enrollment", "Physics", "History"),
]
OPS = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.floordiv}


def roster(rng, i):
    topic, a, b = SETTINGS[i % len(SETTINGS)]
    names = rng.sample(NAMES, 6)
    both, singles = names[:3], names[3:]
    split = 1 + (i // len(SETTINGS)) % 2
    left, right = both + singles[:split], both + singles[split:]
    order = both + singles
    for group in (left, right, order):
        rng.shuffle(group)
    lists = f"{a}: {', '.join(left)}\n{b}: {', '.join(right)}"
    table = f"Name | {a} | {b}\n" + "\n".join(
        f"{name} | {'yes' if name in left else 'no'} | {'yes' if name in right else 'no'}"
        for name in order)
    questions = ("both groups", "exactly one of the two groups")
    prompts = [f"{topic}\n{layout}\nName one person in {rule}. Reply with the name only."
               for layout in (lists, table) for rule in questions]
    # The same six completions are scored in the same order for all four variants.
    return dict(kind="rules", family=topic, prompts=prompts, answers=order,
                both=[n in both for n in order])


def arithmetic(rng, i):
    op = list(OPS)[i % 4]
    x, y = rng.randint(21, 96), rng.randint(3, 19)
    if op == "÷":
        x *= y
    result = OPS[op](x, y)
    delta = 1 if (i // 4) % 2 else -1
    if result < 11 or len(str(result)) != len(str(result + delta)):
        return None
    expression = f"{x} {op} {y}"
    templates = [
        "The value of {} is {}.",
        "For the expression {}, the result is {}.",
        "Calculating {} gives an answer of {}.",
        "The answer I get for {} is {}.",
    ]
    template = templates[(i // 8) % len(templates)]
    # The two long variants differ only in their final numeral.
    short = [str(result), str(result + delta)]
    answers = short + [template.format(expression, n) for n in short]
    return dict(kind="length", family=op, prompts=[f"What is {expression}?"], answers=answers)


def generate(screens, count=200):
    rng = Random(SEED)
    seen = set()
    for builder in (roster, arithmetic):
        for i in range(count):
            for _ in range(1000):
                row = builder(rng, i)
                if row is None:
                    continue
                keys = {prompt_key(p) for p in row["prompts"]}
                if len(keys) != len(row["prompts"]) or keys & seen:
                    continue
                if any(screen.reason(p) for p in row["prompts"] for screen in screens):
                    continue
                seen.update(keys)
                yield row
                break
            else:
                raise ValueError(f"No fresh case for {builder.__name__} {i}")


def build():
    sources = [ROOT / "data/pilot" / f"{name}.jsonl" for name in ("train", "validation")]
    prompts = []
    for path in sources:
        with path.open() as stream:
            prompts.extend(row["prompt"] for row in map(json.loads, stream))
    ties = ROOT / "data/ties-v1"
    sources.append(ties / "pairs.jsonl")
    with sources[-1].open() as stream:
        prompts.extend(row[k] for row in map(json.loads, stream) for k in ("tied", "ref"))
    cases = list(generate([load_benchmark(), Benchmark(prompts)]))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / ASSETS["1.7B"]["directory"], local_files_only=True)
    rows = encode(cases, tokenizer)
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "cases.jsonl"
    payload = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Phase 1 cases already frozen. Use a new version.")
    path.write_text(payload)
    locks = json.loads((ties / "adapters.json").read_text())
    if set(locks) != set(RUNS):
        raise ValueError("Missing frozen adapter")
    meta = dict(seed=SEED, sha256=digest(path), adapters=locks,
                screened={str(p.relative_to(ROOT)): digest(p) for p in sources},
                benchmark=ASSETS["benchmark"]["revision"], base=ASSETS["1.7B"]["revision"],
                families=Counter(c["family"] for c in cases), prompts=len(rows),
                completions=sum(len(r["ids"]) for r in rows),
                tokens=sum(len(t) for r in rows for t in r["ids"]),
                longest=max(r["length"] for r in rows))
    manifest = DATA / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Phase 1 manifest changed")
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    target = ROOT / "outputs/soc/phase1.tar.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for name in ("assets.json", "prepare.py", "train_ab.py", "smoke.py", "ranking.py",
                     "evaluate_ties.py", "evaluate_phase1.py", "soc/phase1.sbatch",
                     "data/phase1/cases.jsonl", "data/phase1/manifest.json"):
            archive.add(ROOT / name, arcname=name)
    print(target, target.stat().st_size, digest(target))
    print(meta["families"], meta["prompts"], meta["completions"], meta["tokens"], meta["longest"])


if __name__ == "__main__":
    build()
