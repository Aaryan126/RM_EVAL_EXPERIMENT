"""Evaluate a completed pair and its original matched control on the same GPU."""

import argparse
import gc
import json
from zipfile import ZipFile

import numpy as np
import torch
from peft import PeftModel

import evaluate_phase1 as phase1
import evaluate_ties as ties
from compare_ab import FILES
from prepare import ROOT, digest
from smoke import load_classifier
from train_ab import CONSISTENCY, PHASE2, predict

DATA = ROOT / "data/phase2"


def suites(seed=42):
    report = json.loads((DATA / "report.json").read_text())
    cases, meta = phase1.read_cases()
    holdout = DATA / "holdout.jsonl"
    if (
        digest(holdout) != report["holdout"]
        or meta["sha256"] != report["phase1"]
        or digest(ties.DATA / "pairs.jsonl") != report["ties"]
    ):
        raise ValueError("Validation suite mismatch")
    fresh = list(map(json.loads, holdout.read_text().splitlines()))
    return report, cases, ties.read_suite(), fresh, meta["adapters"][f"{seed}-A"]


def check_config(config, arm, report, seed=42):
    expected = {
        "seed": seed,
        "train_sha256": report[PHASE2[arm]]["sha256"],
        "validation_sha256": report["validation"]["sha256"],
        "rank": 16,
        "alpha": 32,
        "listwise": arm == "E",
        "consistency": CONSISTENCY if arm == "G" else 0.0,
        "revision": report["tokenizer_revision"],
        "dtype": "torch.bfloat16",
        "trainable": 17434624,
    }
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{arm}: unexpected {key}")


def validate(data, arm, adapter, report):
    if (
        data["arm"] != arm
        or data["adapter"] != adapter
        or data["suites"] != [report[k] for k in ("phase1", "ties", "holdout")]
    ):
        raise ValueError(f"{arm}: changed model or validation data")
    for field, shape in {
        "rules": (200, 4, 6),
        "length": (200, 4),
        "ties": (2000, 2, 6),
        "fresh": (100, 3, 4),
    }.items():
        scores = np.asarray(data[field])
        if scores.shape != shape or not np.isfinite(scores).all():
            raise ValueError(f"{arm}: invalid scores in {field}")


def evaluate(pair, seed=42):
    if (pair, seed) not in {("DE", 42), ("FG", 42), ("F", 43), ("F", 44)}:
        raise ValueError("Unexpected experiment and seed")
    report, cases, groups, fresh, baseline = suites(seed)
    runs = ROOT / "runs"
    output = f"phase2-{pair}"
    if pair == "F":
        runs = runs / str(seed)
        output = f"repeat-F-{seed}"
    tokenizer, base = load_classifier("1.7B", "cuda")
    rows = phase1.encode(cases, tokenizer)
    tie_rows = ties.encode(groups, tokenizer)
    fresh_rows = phase1.encode(fresh, tokenizer)
    temp = ROOT / f"{output}.zip.part"
    with ZipFile(temp, "w") as archive:
        for arm in "A" + pair:
            folder = ROOT / ties.RUNS[f"{seed}-A"] if arm == "A" else runs / arm
            adapter = baseline
            if arm != "A":
                info = json.loads((folder / "metrics.json").read_text())
                check_config(info["config"], arm, report, seed)
                if (
                    info["config"]["arm"] != arm
                    or info["updates"] != 560
                    or not info["reload_verified"]
                ):
                    raise ValueError(f"Incomplete run {arm}")
                for name in FILES:
                    if name != "metrics.json" and digest(folder / name) != info["files"][name]:
                        raise ValueError(f"{arm}: corrupt {name}")
                    archive.write(folder / name, f"{arm}/{name}")
                adapter = {k: info["files"][k] for k in baseline}
                _, base = load_classifier("1.7B", "cuda")
            ties.verify_adapter(folder, adapter)
            print(f"Scoring {arm} on Phase 1, Ties v1 and fresh format checks")
            model = PeftModel.from_pretrained(base, folder, is_trainable=False).eval()
            data = phase1.score(model, rows, "cuda", torch.bfloat16)
            data["ties"] = ties.score(model, tie_rows, "cuda", torch.bfloat16).tolist()
            values = np.full((300, 4), np.nan)
            for row in predict(model, fresh_rows, "cuda", torch.bfloat16):
                values[row["id"]] = row["chosen"]
            data.update(
                arm=arm,
                adapter=adapter,
                fresh=values.reshape(100, 3, 4).tolist(),
                suites=[report[k] for k in ("phase1", "ties", "holdout")],
            )
            validate(data, arm, adapter, report)
            archive.writestr(f"{arm}/checks.json", json.dumps(data, allow_nan=False))
            del model, base
            gc.collect()
            torch.cuda.empty_cache()
    temp.replace(temp.with_suffix(""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=["DE", "FG", "F"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.pair, args.seed)
