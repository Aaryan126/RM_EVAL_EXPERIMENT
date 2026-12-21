"""Score blinded HelpSteer2 pairs with nine frozen adapters. No training."""

import gc
import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from peft import PeftModel

from evaluate_ties import RUNS as ORIGINAL
from evaluate_ties import verify_adapter
from prepare import ASSETS, ROOT, fetch
from smoke import load_classifier
from train_ab import predict, tokenize

RUNS = {
    **ORIGINAL,
    "42-F": "../phase2/runs/F",
    "43-F": "../repeat-f/runs/43/F",
    "44-F": "../repeat-f/runs/44/F",
}
DATA = ROOT / "data/human-v1"


def validate(record, key, manifest):
    if (
        record["run"] != key
        or record["adapter"] != manifest["adapters"][key]
        or record["suite"] != manifest["sha256"]
    ):
        raise ValueError(f"{key}: changed adapter or inputs")
    scores = np.asarray(record["scores"])
    if scores.shape != (manifest["prompts"], 2) or not np.isfinite(scores).all():
        raise ValueError(f"{key}: missing or nonfinite scores")


def score(model, rows, device, dtype):
    scores = np.full((len(rows), 2), np.nan)
    for r in predict(model, rows, device, dtype):
        scores[r["id"]] = r["chosen"] + r["rejected"]
    return scores.tolist()


def run():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16 GPU")
    fetch("1.7B", True)
    manifest = json.loads((DATA / "manifest.json").read_text())
    if manifest["base"] != ASSETS["1.7B"]["revision"] or manifest["prompts"] != 1000:
        raise ValueError("Unexpected base or split size")
    for key, folder in RUNS.items():
        verify_adapter(ROOT / folder, manifest["adapters"][key])
    out = ROOT / "scores"
    out.mkdir(exist_ok=True)
    rows = None
    for key, folder in RUNS.items():
        path = out / f"{key}.json"
        if path.exists():
            validate(json.loads(path.read_text()), key, manifest)
            print("Reusing verified scores", key)
            continue
        start = time.monotonic()
        tokenizer, base = load_classifier("1.7B", "cuda")
        if rows is None:
            rows = tokenize(DATA / "pairs.jsonl", tokenizer, manifest)
            if any(r["id"] != i or r["counts"] != (1, 1) for i, r in enumerate(rows)):
                raise ValueError("Expected sequential pairs")
        model = PeftModel.from_pretrained(base, ROOT / folder, is_trainable=False).eval()
        print("Scoring", key)
        record = {
            "run": key,
            "adapter": manifest["adapters"][key],
            "suite": manifest["sha256"],
            "scores": score(model, rows, "cuda", torch.bfloat16),
            "seconds": time.monotonic() - start,
        }
        validate(record, key, manifest)
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(record, allow_nan=False))
        temp.replace(path)
        print(f"Saved {key} in {record['seconds']:.1f}s")
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    temp = ROOT / "human-v1.zip.part"
    with ZipFile(temp, "w", ZIP_DEFLATED) as bundle:
        for key in RUNS:
            bundle.write(out / f"{key}.json", f"{key}.json")
    temp.replace(ROOT / "human-v1.zip")


if __name__ == "__main__":
    run()
