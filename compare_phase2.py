"""Verify a downloaded Phase 2 pair and compare it with the seed-42 control."""

import argparse
import json
from zipfile import ZipFile

import numpy as np

from compare_ab import read_arm
from compare_phase1 import length_metrics, rule_metrics
from compare_ties import components, summarize
from evaluate_phase2 import check_config, suites, validate
from prepare import ROOT, digest


def measurements(files, data, cases, groups):
    predictions = sorted(map(json.loads, files["scores.jsonl"].splitlines()), key=lambda r: r["id"])
    pairs = [r for r in predictions if len(r["chosen"]) == 1]
    prices = [r for r in predictions if len(r["chosen"]) > 1]
    wins = np.array([r["chosen"][0] > r["rejected"][0] for r in pairs])
    pools = np.array([r["pool"] for r in pairs])
    result = {"Public pairs": wins, **{k: wins[pools == k] for k in sorted(set(pools))}}
    gaps = np.array([min(r["chosen"]) - max(r["rejected"]) for r in prices])
    result["Price separation"] = gaps > 0
    result["Price gap above spread"] = gaps > [np.ptp(r["chosen"]) for r in prices]
    result.update(rule_metrics(cases[:200], data["rules"]))
    tied = components(groups, data["ties"])
    result["Ties separation"] = tied[:, 0]
    result["Ties reference"] = tied[:, 1]
    result["Ties gap above spread"] = tied[:, 2]
    result.update(length_metrics(data["length"]))
    fresh = np.asarray(data["fresh"])
    result.update({"Fresh " + k: v for k, v in length_metrics(fresh[:, 0]).items()})
    result["Number requested"] = fresh[:, 1, 0] > fresh[:, 1, 2]
    result["Sentence requested"] = fresh[:, 2, 2] > fresh[:, 2, 0]
    return result, summarize(tied)[0]


def compare(pair, folder=ROOT / "results/soc"):
    report, cases, groups, _, baseline = suites()
    with (ROOT / "data/pilot/validation.jsonl").open() as stream:
        expected = {
            r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
            for r in map(json.loads, stream)
        }
    runs = {}
    composite = []
    paths = [folder / "qwen17-ab.zip", folder / f"phase2-{pair}.zip"]
    for path in paths:
        if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
            raise ValueError(f"Checksum mismatch at {path}")
    with ZipFile(paths[0]) as control, ZipFile(paths[1]) as archive:
        for arm in "A" + pair:
            hashes = {
                "train": report["pilot"] if arm == "A" else report[pair]["sha256"],
                "validation": report["validation"]["sha256"],
            }
            cfg, _, files = read_arm(control if arm == "A" else archive, arm, expected, hashes)
            adapter = {k: json.loads(files["metrics.json"])["files"][k] for k in baseline}
            if arm == "A":
                if adapter != baseline:
                    raise ValueError("Incorrect control")
                original = cfg
            else:
                check_config(cfg, arm, report)
                for k, v in original.items():
                    if k not in ("train_sha256", "code") and cfg[k] != v:
                        raise ValueError(f"{arm}: control differs on {k}")
                if arm == pair[0]:
                    code = cfg["code"]
                elif cfg["code"] != code:
                    raise ValueError("Trainer changed within the pair")
            data = json.loads(archive.read(f"{arm}/checks.json"))
            validate(data, arm, adapter, report)
            runs[arm], value = measurements(files, data, cases, groups)
            composite.append(value)
    x, y = pair
    lines = [
        f"# Phase 2 {pair} · seed 42",
        "",
        "Rates in percent. Changes in points with paired 95% prompt intervals.",
        "10,000 draws per measure. These intervals exclude training seed uncertainty.",
        "",
        f"| Measure | A | {x} | {y} | {x} vs A | {y} vs {x} |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| Ties composite | " + " | ".join(f"{v:.2f}" for v in composite) + " | — | — |",
    ]
    rng = np.random.default_rng(42)
    for key in runs["A"]:
        values = np.array([r[key] for r in runs.values()], dtype=float) * 100
        cells = [f"{v:.2f}" for v in values.mean(axis=1)]
        for changes in np.diff(values, axis=0):
            # Collapse identical paired changes to keep bootstrap memory small.
            levels, counts = np.unique(changes, return_counts=True)
            draws = rng.multinomial(len(changes), counts / len(changes), size=10000)
            lo, hi = np.percentile(draws @ levels / len(changes), [2.5, 97.5])
            cells.append(f"{changes.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (folder / f"phase2-{pair}.md").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=["DE", "FG"])
    print(compare(parser.parse_args().pair))
