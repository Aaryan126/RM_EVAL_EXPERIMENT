"""Build original paired Ties questions. Never add these rows to training."""
import calendar
import json
import math
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from itertools import permutations
from random import Random
from string import ascii_uppercase

from audit_candidates import prompt_key
from prepare import ROOT, ASSETS, digest
from prompt_screen import Benchmark, load_benchmark

SUITE = ROOT / "data/ties-v1"
SEED = 20261220
NAMES = "Ari Bea Cam Dev Eli Fay Gus Hal Ina Jo Kit Lea Max Nia Oli Paz Raj Sam Uma Zoe".split()
UNITS = {"m": 1000, "cm": 10, "mm": 1, "km": 1000000}
ORDERS = ("first", "second", "last")


def factors(r):
    n = r.randrange(120, 2400)
    good = [x for x in range(10, 100) if n % x == 0]
    if len(good) < 3:
        return
    bad = [x for x in range(10, 100) if n % x]
    return f"Positive divisors of {n}", list(map(str, r.sample(good, 3) + r.sample(bad, 3)))


def fractions(r):
    a, b = sorted(r.sample(range(3, 37), 2))
    if math.gcd(a, b) != 1:
        return
    choices = [f"{a*k+d}/{b*k}" for k, d in zip(r.sample(range(3, 19), 6), [0, 0, 0, 1, -1, 2])]
    return f"Fractions equal to {a}/{b}", choices


def sorting(r):
    side = r.choice(["largest", "smallest"])
    return f"The three {side} numbers in the list", list(map(str, r.sample(range(100, 1000), 6)))


def logic(r):
    people = r.sample(NAMES, 6)
    left = r.sample(people, 3)
    right = [p for p in people if p not in left][:2] + left[:2]
    r.shuffle(right)
    return (f"People in exactly one club. Art = {', '.join(left)}. Music = {', '.join(right)}", people)


def dates(r):
    start = date(r.randrange(2001, 2040), r.randrange(1, 13), 1)
    weekday = r.randrange(7)
    first = start + timedelta(days=(weekday - start.weekday()) % 7)
    good = [first + timedelta(days=i) for i in (0, 7, 14)]
    bad = [x + timedelta(days=r.choice([1, 2, 3, 5])) for x in good]
    return f"Dates that fall on a {calendar.day_name[weekday]}", [d.isoformat() for d in good + bad]


def units(r):
    n = r.randrange(101, 999)
    choices = []
    for unit in ("m", "cm", "mm"):
        amount = n * (UNITS["km"] // UNITS[unit])
        choices.extend([f"{amount} {unit}", f"{amount + r.choice([-1, 1]) * (UNITS['km'] // UNITS[unit])} {unit}"])
    return f"Lengths equal to {n} km", choices


def geometry(r):
    a, b, c = r.sample(range(3, 16), 3)
    sides = [(a, b*c), (b, a*c), (c, a*b)]
    return (f"Rectangle dimensions with area {a*b*c} square units",
            [f"{x} x {y+d}" for x, y in sides for d in (0, r.choice([-1, 1]))])


def strings(r):
    text = "".join(r.sample(ascii_uppercase, 12))
    good = [text[i:i+3] for i in r.sample(range(10), 3)]
    return f"Contiguous three-letter substrings of {text}", good + [x[::-1] for x in good]


def ordering(r):
    chars = r.sample(ascii_uppercase, 5)
    options = ["".join(p) for p in permutations(chars) if p.index(chars[0]) < p.index(chars[1])]
    good = r.sample(options, 3)
    return (f"Permutations of {''.join(chars)} with {chars[0]} before {chars[1]}",
            good + [x[::-1] for x in good])


def table(r):
    items = r.sample(list(ascii_uppercase), 6)
    cost, stock = r.randrange(20, 80), r.randrange(10, 40)
    offsets = [(-2, 0), (0, 2), (-1, 1), (1, 1), (-1, -1), (2, 0)]
    r.shuffle(offsets)
    rows = [f"{k} {cost+x} {stock+y}" for k, (x, y) in zip(items, offsets)]
    r.shuffle(rows)
    return (f"Products with cost at most {cost} and stock at least {stock}. "
            "Rows (ID cost stock) = " + ", ".join(rows), items)


FAMILIES = (factors, fractions, sorting, logic, dates, units, geometry, strings, ordering, table)


def matches(family, rule, options):
    """Solve the printed rule using only visible inputs, after shuffling the choices."""
    import re

    nums = [int(n) for n in re.findall(r"\d+", rule)]
    tail = rule.split()[-1]
    if family == "factors":
        return {s for s in options if nums[0] == int(s) * (nums[0] // int(s))}
    if family == "fractions":
        return {s for s in options if Fraction(s) == Fraction(tail)}
    if family == "sorting":
        return set(sorted(options, key=int, reverse="largest" in rule)[:3])
    if family == "logic":
        left, right = re.findall(r"= ([^.]+)", rule)
        return set(left.split(", ")) ^ set(right.split(", "))
    if family == "dates":
        return {s for s in options if date.fromisoformat(s).strftime("%A") == tail}
    if family == "units":
        meters = {"m": 1, "cm": 100, "mm": 1000}
        return {s for s in options if int(s.split()[0]) == nums[0] * 1000 * meters[s.split()[1]]}
    if family == "geometry":
        return {s for s in options if math.prod(map(int, s.split(" x "))) == nums[0]}
    if family == "strings":
        return {s for s in options if len(s) == 3 and s in tail}
    if family == "ordering":
        letters, first, last = rule.split()[2::2]
        return {s for s in options if sorted(s) == sorted(letters) and s.index(first) < s.index(last)}
    if family == "table":
        return {k for k, cost, stock in re.findall(r"([A-Z]) (\d+) (\d+)", rule)
                if int(cost) <= nums[0] and int(stock) >= nums[1]}
    raise ValueError(family)


def generate(screens, per_family=200):
    r = Random(SEED)
    seen = set()
    for family in FAMILIES:
        count = 0
        for _ in range(100 * per_family):
            case = family(r)
            if case is None:
                continue
            rule, choices = case
            # A new order alone is not a new question.
            key = (prompt_key(rule), tuple(sorted(choices)))
            if key in seen:
                continue
            r.shuffle(choices)
            valid = matches(family.__name__, rule, choices)
            if len(set(choices)) != 6 or len(valid) != 3 or not valid <= set(choices):
                raise ValueError(f"Invalid options for {rule}")
            good = [s for s in choices if s in valid]
            ordinal = count % 3
            options = " | ".join(choices)
            if count % 2:
                stem = f"Find matches for this category: {rule}.\nOptions: {options}\n"
                suffix = "Copy {} matching option exactly. Output nothing else."
            else:
                stem = f"Category: {rule}.\nList: {options}\n"
                suffix = "Return only {} matching entry as written."
            tied = stem + suffix.format("any one")
            ref = stem + suffix.format("the " + ORDERS[ordinal]) + " Use list order."
            if any(screen.reason(q) for screen in screens for q in (tied, ref)):
                continue
            seen.add(key)
            yield dict(pool=family.__name__, options=choices, tied=tied, ref=ref,
                       valid=good, answer=good[ordinal])
            count += 1
            if count == per_family:
                break
        else:
            raise ValueError(f"Too few groups for {family.__name__}")


def build():
    pilot = ROOT / "data/pilot"
    paths = [pilot / f"{part}.jsonl" for part in ("train", "validation")]
    prompts = []
    for path in paths:
        with path.open() as stream:
            prompts.extend(json.loads(line)["prompt"] for line in stream)
    cases = list(generate([load_benchmark(), Benchmark(prompts)]))
    if len({prompt_key(case[k]) for case in cases for k in ("tied", "ref")}) != 4000:
        raise ValueError("Duplicate or missing prompt")
    SUITE.mkdir(parents=True, exist_ok=True)
    path = SUITE / "pairs.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in cases)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Frozen suite changed. Use a new version.")
    path.write_text(payload)
    meta = dict(seed=SEED, sha256=digest(path), pools=Counter(row["pool"] for row in cases),
                pilot={p.name: digest(p) for p in paths}, benchmark=ASSETS["benchmark"]["revision"])
    (SUITE / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    build()
