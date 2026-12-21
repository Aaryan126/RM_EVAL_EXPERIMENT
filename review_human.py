"""Review shared errors on the primary HelpSteer2 split. Keep all text local."""

import gzip
import json
from collections import defaultdict

import numpy as np

from build_human import PREF
from compare_human import DATA, ROOT, load
from prepare import digest

RESULTS = ROOT / "results/soc"


def outcomes(labels, scores):
    """Require strict agreement. A tie in any run puts the pair in the middle group."""
    raw = np.asarray(list(scores.values()))
    sign = 1 - 2 * np.array([r["winner"] for r in labels])
    margins = (raw[..., 0] - raw[..., 1]) * sign
    return (margins < 0).all(axis=0), (margins > 0).all(axis=0)


def features(pair, label, direct, ratings):
    win = label["winner"]
    answers = pair["chosen"] + pair["rejected"]
    preferred, other = answers[win], answers[1 - win]
    strength = direct["preference_strength"]
    expected = [direct["response_1"], direct["response_2"]]
    if strength > 0:
        expected.reverse()
    if (
        direct["split"] != "train"
        or direct["prompt"] != pair["prompt"]
        or not strength
        or abs(strength) != label["strength"]
        or expected != [preferred, other]
    ):
        raise ValueError(f"Preference mismatch at source line {label['line']}")
    votes = direct["all_preferences_unprocessed"]
    if not votes:
        raise ValueError(f"Missing votes at source line {label['line']}")
    gap = pair["tokens"][win] - pair["tokens"][1 - win]
    if not gap or (gap > 0) != (label["direction"] == "longer"):
        raise ValueError(f"Length mismatch at source line {label['line']}")
    result = {k: label[k] for k in ("direction", "strength", "topic")}
    result["Opposing vote"] = any(v["strength"] * strength < 0 for v in votes)
    result["Token gap"] = "<50" if abs(gap) < 50 else "50–149" if abs(gap) < 150 else "150+"
    for key in ("correctness", "helpfulness", "verbosity"):
        delta = ratings[preferred][key] - ratings[other][key]
        result[key + " difference"] = delta
    return result


def read_features(labels):
    audit = json.loads((DATA / "audit.json").read_text())
    folder = ROOT / "data/candidates/helpsteer2"
    train = folder / "train.jsonl.gz"
    pref = folder / "preference/preference.jsonl.gz"
    if not pref.exists():
        pref = PREF
    if (
        digest(train) != audit["source"]["sha256"][train.name]
        or digest(pref) != audit["preference_sha256"]
    ):
        raise ValueError("Changed HelpSteer2 source files")
    pairs = list(map(json.loads, (DATA / "pairs.jsonl").read_text().splitlines()))
    ratings = {p["prompt"]: {} for p in pairs}
    with gzip.open(train) as source:
        for row in map(json.loads, source):
            if row["prompt"] in ratings:
                ratings[row["prompt"]][row["response"]] = row
    needed = {r["line"] for r in labels}
    with gzip.open(pref) as source:
        direct = {i: json.loads(line) for i, line in enumerate(source) if i in needed}
    return [
        features(pair, lab, direct[lab["line"]], ratings[pair["prompt"]])
        for pair, lab in zip(pairs, labels, strict=True)
    ]


def report(rows, wrong, right, tags):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups["All"].append(i)
        for key, value in row.items():
            groups[f"{key} {value}"].append(i)
        groups[f"{row['direction']} gap {row['Token gap']}"].append(i)
        groups[f"Strength {row['strength']} gap {row['Token gap']}"].append(i)
    lines = [
        "# Shared errors on HelpSteer2",
        "",
        "Each pair counts once. All nine scores must agree strictly for either column.",
        "Differences use the preferred answer minus the alternative. Token gaps are absolute.",
        "An opposing vote means at least one raw vote favored the other answer. Ties are neutral.",
        "",
        "| Group | Pairs | All wrong | Rate | All right |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, ids in sorted(groups.items()):
        count = wrong[ids].sum()
        lines.append(
            f"| {name} | {len(ids)} | {count} | {count / len(ids):.1%} | {right[ids].sum()} |"
        )
    if tags:
        if sorted(i for group in tags.values() for i in group) != np.flatnonzero(wrong).tolist():
            raise ValueError("Review tags must cover each shared error exactly once")
        lines += [
            "",
            "## Exploratory reading of reviewer comments",
            "",
            "One main theme per error. These tags describe reviewer concerns. They cannot establish causes.",
            "",
            "| Theme | Pairs | Shorter winner | Longer winner | Opposing vote |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for theme, ids in tags.items():
            short = sum(rows[i]["direction"] == "shorter" for i in ids)
            split = sum(rows[i]["Opposing vote"] for i in ids)
            lines.append(f"| {theme} | {len(ids)} | {short} | {len(ids) - short} | {split} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    labels, scores = load(RESULTS, DATA)
    path = RESULTS / "human-review.json"
    tags = json.loads(path.read_text()) if path.exists() else None
    summary = report(read_features(labels), *outcomes(labels, scores), tags)
    (RESULTS / "human-errors.md").write_text(summary)
    print(summary)
