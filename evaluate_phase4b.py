"""Export one verified adapter and its independent validation scores."""

import argparse
import json
from zipfile import ZipFile

import numpy as np
import torch
from peft import PeftModel

import evaluate_human as human
import evaluate_ties as ties
from compare_ab import FILES
from prepare import ROOT, digest
from smoke import load_classifier
from train_ab import PHASE4B, tokenize

DATA = ROOT / "data/phase4b"


def validate(record, arm, report, info, seed=42):
    cfg = info["config"]
    expected = {
        "arm": arm,
        "rank": 16,
        "alpha": 32,
        "penalty": 0,
        "seed": seed,
        "train_sha256": report[arm]["sha256"],
        "validation_sha256": report["validation"]["sha256"],
        "dtype": "torch.bfloat16",
        "code": report["code"],
        "revision": report["tokenizer_revision"],
    }
    if arm in ("K", "L"):
        expected["epochs"] = report[arm]["epochs"]
    if (
        not info["reload_verified"]
        or info["updates"] != {"K": 1119, "L": 1120}.get(arm, 579)
        or any(cfg[k] != v for k, v in expected.items())
    ):
        raise ValueError(f"{arm}: unexpected training run")
    if record["arm"] != arm or record["adapter"] != info["files"]["adapter_model.safetensors"]:
        raise ValueError(f"{arm}: wrong adapter")
    for name, shape in (("human-v1", (1000, 2)), ("ties-v1", (2000, 2, 6))):
        scores = np.asarray(record[name])
        if (
            record["suites"][name] != report[name]
            or scores.shape != shape
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"{arm}: invalid {name} scores")


def evaluate(arm, seed=42):
    if seed != 42 and arm not in ("I", "J", "K", "L"):
        raise ValueError("No repeats for this arm")
    folder = ROOT / "runs" / arm if seed == 42 else ROOT / "runs" / str(seed) / arm
    data = ROOT / "data/phase-j" if arm == "J" else DATA
    if arm in ("K", "L"):
        data = ROOT / "data/scale"
    report = json.loads((data / "report.json").read_text())
    info = json.loads((folder / "metrics.json").read_text())
    for name in FILES[1:]:
        if digest(folder / name) != info["files"][name]:
            raise ValueError(f"{arm}: corrupt {name}")
    tokenizer, base = load_classifier("1.7B", "cuda")
    model = PeftModel.from_pretrained(base, folder, is_trainable=False).eval()
    suites = {k: digest(ROOT / "data" / k / "pairs.jsonl") for k in ("human-v1", "ties-v1")}
    pairs = tokenize(
        human.DATA / "pairs.jsonl", tokenizer, {"sha256": report["human-v1"], "prompts": 1000}
    )
    if any(r["id"] != i or r["counts"] != (1, 1) for i, r in enumerate(pairs)):
        raise ValueError("Unexpected human pair order")
    print(f"Scoring {arm} on human preferences and Ties")
    record = {
        "arm": arm,
        "adapter": info["files"]["adapter_model.safetensors"],
        "suites": suites,
        "human-v1": human.score(model, pairs, "cuda", torch.bfloat16),
        "ties-v1": ties.score(
            model, ties.encode(ties.read_suite(), tokenizer), "cuda", torch.bfloat16
        ).tolist(),
    }
    validate(record, arm, report, info, seed)
    name = f"phase4b-{arm}" if seed == 42 else f"repeat-{arm}-{seed}"
    if seed == 42 and arm in ("K", "L"):
        name = f"scale-{arm}"
    temp = ROOT / f"{name}.zip.part"
    with ZipFile(temp, "w") as archive:
        for name in FILES:
            archive.write(folder / name, f"{arm}/{name}")
        archive.writestr(f"{arm}/checks.json", json.dumps(record, allow_nan=False))
    temp.replace(temp.with_suffix(""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=PHASE4B)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    args = parser.parse_args()
    evaluate(args.arm, args.seed)
