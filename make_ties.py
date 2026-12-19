"""Build original answer groups with several correct choices and near misses."""
import json
from random import Random
from string import ascii_uppercase

from prepare import ROOT

NAMES = "Ari Bea Cam Dev Eli Fay Gus Hal Ina Jo Kit Lea Max Nia Oli Paz Raj Sam Uma Zoe".split()


def teams(rng):
    """Both teams share some members. Every wrong choice is still on one team."""
    people = rng.sample(NAMES, 9)
    first, second = people[:6], people[3:]
    rng.shuffle(first)
    rng.shuffle(second)
    prompt = (f"The design team is {', '.join(first)}. The testing team is {', '.join(second)}. "
              "Name one person on both teams. Reply with just the name.")
    return prompt, people, set(first) & set(second)


def sums(rng):
    target = rng.randint(30, 250)
    pairs = [(x, target - x + delta) for x, delta in
             zip(rng.sample(range(2, target // 2), 6), [0, 0, 0, -1, 1, 2])]
    choices = [f"{a} + {b}" for a, b in pairs]
    valid = {text for text, (a, b) in zip(choices, pairs) if a + b == target}
    rng.shuffle(choices)
    prompt = (f"Which of these sums equals {target}? {' | '.join(choices)}. "
              "Copy one matching expression exactly.")
    return prompt, choices, valid


def codes(rng):
    letter = rng.choice(ascii_uppercase)
    alphabet = ascii_uppercase.replace(letter, "")
    codes = set()
    for count in (2, 1, 3):
        goal = len(codes) + 3
        while len(codes) < goal:
            chars = [letter] * count + rng.sample(alphabet, 6 - count)
            rng.shuffle(chars)
            codes.add("".join(chars))
    choices = sorted(codes)
    rng.shuffle(choices)
    prompt = (f"From {', '.join(choices)}, pick a code with exactly two occurrences "
              f"of {letter}. Return just the code.")
    return prompt, choices, {s for s in choices if s.count(letter) == 2}


def timetable(rng):
    start = rng.randint(7, 19) * 60 + rng.randrange(60)
    minutes = [start + offset for offset in (-10, -1, 0, 10, 29, 30, 35)]
    times = [f"{m // 60:02d}:{m % 60:02d}" for m in minutes]
    valid = {t for t, m in zip(times, minutes) if start <= m < start + 30}
    low, high = times[2], times[5]
    rng.shuffle(times)
    prompt = (f"I can leave at or after {low} but before {high} today. "
              f"Departures are {', '.join(times)}. Give one possible departure as HH:MM.")
    return prompt, times, valid


def prices(rng):
    budget = rng.randint(15, 95)
    products = rng.sample(["lamp", "rug", "desk", "chair", "shelf", "clock",
                           "mirror", "vase", "frame", "stool", "fan", "radio"], 6)
    offsets = [-3, -1, 0, 1, 2, 4]
    rng.shuffle(offsets)
    prices = {item: budget + diff for item, diff in zip(products, offsets)}
    menu = ", ".join(f"{item} ${price}" for item, price in prices.items())
    prompt = (f"Prices include tax. {menu}. I can spend at most ${budget}. "
              "Give only the name of one item I can afford.")
    return prompt, products, {item for item, price in prices.items() if price <= budget}


def generate(seed=42, per_family=200):
    """Keep each prompt and its equally valid answers in one record."""
    rng = Random(seed)
    seen = set()
    for family in (teams, sums, codes, timetable, prices):
        made = 0
        for _ in range(10 * per_family):
            prompt, choices, valid = family(rng)
            if prompt in seen:
                continue
            if len(valid) != 3 or not valid.issubset(choices):
                raise ValueError(f"Bad choices for {prompt}")
            # Match the class counts. Never pick a winner among the valid answers.
            wrong = sorted(set(choices) - valid)
            seen.add(prompt)
            yield dict(family=family.__name__, prompt=prompt,
                       valid=rng.sample(sorted(valid), 3), invalid=rng.sample(wrong, 3))
            made += 1
            if made == per_family:
                break
        if made != per_family:
            raise ValueError(f"Too few distinct prompts for {family.__name__}")


if __name__ == "__main__":
    path = ROOT / "data/candidates/original/ties.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(generate())
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} candidate groups to {path}")
