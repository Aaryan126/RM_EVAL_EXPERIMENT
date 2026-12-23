"""Compare H and I or K and L at seed 42 against the same frozen A predictions."""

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


def human_results(labels, scores, gaps, arms="HI", title="Phase 4B"):
    gold = np.array([r["winner"] for r in labels])
    direction = np.array([r["direction"] for r in labels])
    first, second = arms
    raw = np.asarray([scores[k] for k in "A" + arms])
    wins = ((raw[..., 0] - raw[..., 1]) * (1 - 2 * gold) > 0).astype(float) * 100
    masks = {
        "Human overall": np.ones(len(labels), bool),
        "Gap under 50": gaps < 50,
        "Shorter winner": direction == "shorter",
        "Longer winner": direction == "longer",
    }
    lines = [
        f"# {title} · seed 42",
        "",
        "Primary comparison uses all human pairs. Tied scores count as misses.",
        "Differences are percentage points. Intervals use 10,000 paired draws within length direction.",
        "They exclude training seed uncertainty. Other rows are exploratory.",
        "",
        f"| Measure | Pairs | A | {first} | {second} | {first} − {second} (95%) | {first} − A | {second} − A |",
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
        active = report
        if arm in ("J", "K", "L"):
            folder_name = "phase-j" if arm == "J" else "scale"
            data = ROOT / "data" / folder_name
            active = json.loads((data / "report.json").read_text())
            for key in ("validation", "pilot", "human-v1", "ties-v1", "tokenizer_revision"):
                if active[key] != report[key]:
                    raise ValueError(f"{arm} differs from baseline on {key}")
            if arm == "J" and active["I"] != report["I"]:
                raise ValueError("Changed I reference")
            if digest(data / f"{arm}.jsonl") != active[arm]["sha256"]:
                raise ValueError(f"Changed {arm} split")
            if arm == "L" and active[arm]["sha256"] != report["pilot"]:
                raise ValueError("L must reuse the original pilot")
        if arm == "A":
            name = "qwen17-ab" if seed == 42 else "ranks-43-44"
        elif seed == 42 and arm in ("K", "L"):
            name = f"scale-{arm}"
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
                if arm in ("K", "L"):
                    losses = np.asarray(json.loads(files["loss.json"]))
                    if losses.shape != (info["updates"],) or not np.isfinite(losses).all():
                        raise ValueError(f"{arm}: incomplete loss history")
                reference = {**original, "epochs": 2} if arm == "L" else original
                if any(
                    cfg[k] != v for k, v in reference.items() if k not in ("code", "train_sha256")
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
        if "K" in arms:
            for pool in ("instructions", "tulu_math", "tulu_questions"):
                guardrails[arm][pool] = 100 * metrics["by_pool"][pool]
        if "J" in arms or "K" in arms:
            prices = [
                r
                for r in map(json.loads, files["scores.jsonl"].splitlines())
                if r["pool"] == "ties"
            ]
            guardrails[arm]["Affordable on top"] = 100 * np.mean(
                [max(r["chosen"]) > max(r["rejected"]) for r in prices]
            )
    return labels, human, gaps, guardrails


def compare(folder=RESULTS, scale=False):
    arms, title, filename = (
        ("KL", "Scale", "scale-KL.md") if scale else ("HI", "Phase 4B", "phase4b.md")
    )
    labels, human, gaps, guardrails = load_seed(folder, 42, "A" + arms)
    lines = human_results(labels, human, gaps, arms, title)
    lines += ["", f"| Validation | A | {arms[0]} | {arms[1]} |", "| --- | ---: | ---: | ---: |"]
    for key in guardrails["A"]:
        lines.append(
            f"| {key} | " + " | ".join(f"{guardrails[a][key]:.2f}" for a in "A" + arms) + " |"
        )
    text = "\n".join(lines) + "\n"
    (folder / filename).write_text(text)
    print(text)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true", help="Compare K and L against A")
    compare(scale=parser.parse_args().scale)
