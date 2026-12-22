"""Compare H and I at seed 42 against the same frozen A predictions."""

import json
from zipfile import ZipFile

import numpy as np

from compare_ab import read_arm
from compare_human import DATA as HUMAN
from compare_human import interval, load
from compare_ties import components, read_suite, summarize
from evaluate_phase4b import DATA, validate
from prepare import ROOT, digest

RESULTS = ROOT / "results/soc"


def checked(path):
    if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError(f"Checksum mismatch at {path}")
    return ZipFile(path)


def human_results(labels, scores, gaps):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    raw = np.asarray([scores[k] for k in "AHI"])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    masks = {
        "Human overall": np.ones(len(labels), bool),
        "Gap under 50": gaps < 50,
        "Shorter winner": direction == "shorter",
        "Longer winner": direction == "longer",
    }
    lines = [
        "# Phase 4B · seed 42",
        "",
        "Primary comparison uses all human pairs. Tied scores count as misses.",
        "Differences are percentage points. Intervals use 10,000 paired draws within length direction.",
        "They exclude training seed uncertainty. Other rows are exploratory.",
        "",
        "| Measure | Pairs | A | H | I | H − I (95%) | H − A | I − A |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for name, mask in masks.items():
        a, h, i = wins[:, mask].mean(axis=1)
        lo, hi = interval((wins[1] - wins[2])[mask], direction[mask], rng)
        lines.append(
            f"| {name} | {mask.sum()} | {a:.2f} | {h:.2f} | {i:.2f} | {h - i:+.2f} [{lo:+.2f}, {hi:+.2f}] | {h - a:+.2f} | {i - a:+.2f} |"
        )
    return lines


def load_seed(folder, seed, arms):
    report = json.loads((DATA / "report.json").read_text())
    labels, baseline = load(folder, HUMAN)
    pairs = map(json.loads, (HUMAN / "pairs.jsonl").read_bytes().splitlines())
    gaps = np.array([abs(a - b) for a, b in (r["tokens"] for r in pairs)])
    manifest = json.loads((HUMAN / "manifest.json").read_text())
    cases = read_suite()
    for name in ("human-v1", "ties-v1"):
        if digest(ROOT / "data" / name / "pairs.jsonl") != report[name]:
            raise ValueError(f"Changed {name} validation")
    path = ROOT / "data/pilot/validation.jsonl"
    if digest(path) != report["validation"]["sha256"]:
        raise ValueError("Changed pilot validation")
    expected = {
        r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
        for r in map(json.loads, path.read_bytes().splitlines())
    }
    key = f"{seed}-A"
    human = {"A": baseline[key]}
    with checked(folder / "ties-v1.zip") as archive:
        control = json.loads(archive.read(f"{key}.json"))
    if (
        control["run"] != key
        or control["suite"] != report["ties-v1"]
        or control["adapter"] != manifest["adapters"][key]
    ):
        raise ValueError("Wrong Ties control")
    guardrails = {}
    for arm in arms:
        if arm == "J":
            j_report = json.loads((ROOT / "data/phase-j/report.json").read_text())
            for key in ("validation", "pilot", "I", "human-v1", "ties-v1", "tokenizer_revision"):
                if j_report[key] != report[key]:
                    raise ValueError(f"J differs from I on {key}")
            if digest(ROOT / "data/phase-j/J.jsonl") != j_report["J"]["sha256"]:
                raise ValueError("Changed J split")
        active = j_report if arm == "J" else report
        if arm == "A":
            name = "qwen17-ab" if seed == 42 else "ranks-43-44"
        else:
            name = f"phase4b-{arm}" if seed == 42 else f"repeat-{arm}-{seed}"
        prefix = f"{seed}/" if seed != 42 and arm == "A" else ""
        train = report["pilot"] if arm == "A" else active[arm]["sha256"]
        hashes = {"train": train, "validation": report["validation"]["sha256"]}
        with checked(folder / f"{name}.zip") as archive:
            cfg, metrics, files = read_arm(archive, arm, expected, hashes, prefix)
            info = json.loads(files["metrics.json"])
            if arm == "A":
                if cfg["seed"] != seed or any(
                    info["files"][k] != v for k, v in control["adapter"].items()
                ):
                    raise ValueError("Wrong pilot control")
                original = cfg
                tied = control["scores"]
            else:
                if any(
                    cfg[k] != v for k, v in original.items() if k not in ("code", "train_sha256")
                ):
                    raise ValueError(f"{arm}: training settings differ from A")
                data = json.loads(archive.read(f"{arm}/checks.json"))
                validate(data, arm, active, info, seed)
                human[arm] = data["human-v1"]
                tied = data["ties-v1"]
        guardrails[arm] = {
            "Public pairs": 100 * metrics["pair_accuracy"],
            "WildGuard": 100 * metrics["by_pool"]["wildguard"],
            "Price separation": 100 * metrics["ties"]["all_correct_above_wrong"],
            "Ties v1 composite": summarize(components(cases, tied))[0],
        }
        if "J" in arms:
            prices = [
                r
                for r in map(json.loads, files["scores.jsonl"].splitlines())
                if r["pool"] == "ties"
            ]
            guardrails[arm]["Affordable on top"] = 100 * np.mean(
                [max(r["chosen"]) > max(r["rejected"]) for r in prices]
            )
    return labels, human, gaps, guardrails


def compare(folder=RESULTS):
    labels, human, gaps, guardrails = load_seed(folder, 42, "AHI")
    lines = human_results(labels, human, gaps)
    lines += ["", "| Validation | A | H | I |", "| --- | ---: | ---: | ---: |"]
    for key in guardrails["A"]:
        lines.append(f"| {key} | " + " | ".join(f"{guardrails[a][key]:.2f}" for a in "AHI") + " |")
    text = "\n".join(lines) + "\n"
    (folder / "phase4b.md").write_text(text)
    print(text)


if __name__ == "__main__":
    compare()
