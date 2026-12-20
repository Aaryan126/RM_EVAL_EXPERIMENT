"""Offline validation of the six frozen adapters. No optimizer or benchmark inputs."""
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

from prepare import ROOT, digest, fetch
from smoke import load_classifier
from train_ab import LIMIT, predict

DATA = ROOT / "data/ties-v1"
RUNS = {
    "42-A": "../runs/A",
    "42-C": "../rank64/runs/C",
    **{f"{seed}-{arm}": f"../ranks-43-44/runs/{seed}/{arm}"
       for seed in (43, 44) for arm in ("A", "C")},
}


def read_suite():
    meta = json.loads((DATA / "manifest.json").read_text())
    path = DATA / "pairs.jsonl"
    if digest(path) != meta["sha256"]:
        raise ValueError(f"Changed suite: {path}")
    cases = list(map(json.loads, path.read_text().splitlines()))
    if len(cases) != 2000:
        raise ValueError("Incomplete suite")
    return cases


def encode(cases, tokenizer):
    """Keep scores in the displayed option order. No gold labels enter inference."""
    rows = []
    for i, case in enumerate(cases):
        for kind in ("tied", "ref"):
            messages = [[{"role": "user", "content": case[kind]},
                         {"role": "assistant", "content": option}] for option in case["options"]]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
            length = max(map(len, ids))
            if len(set(map(tuple, ids))) != 6 or length > LIMIT:
                raise ValueError(f"Invalid tokenization at {i}/{kind}")
            rows.append(dict(id=len(rows), pool=case["pool"], ids=[torch.tensor(x) for x in ids],
                             length=length, counts=(6, 0)))
    return rows


def score(model, rows, device, dtype):
    scores = np.full((len(rows), 6), np.nan)
    for result in predict(model, rows, device, dtype):
        scores[result["id"]] = result["chosen"]
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete predictions")
    return scores.reshape(-1, 2, 6)


def verify_adapter(folder, expected):
    for name, sha in expected.items():
        if digest(folder / name) != sha:
            raise ValueError(f"Wrong adapter: {folder / name}")


def run():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16 GPU is required")
    fetch("1.7B", True)
    cases = read_suite()
    locks = json.loads((DATA / "adapters.json").read_text())
    for key, folder in RUNS.items():
        verify_adapter(Path(folder), locks[key])
    output = Path("scores")
    output.mkdir(exist_ok=True)
    rows = None
    for key, folder in RUNS.items():
        target = output / f"{key}.json"
        if target.exists():
            print("Skipping saved file", target)
            continue
        start = time.monotonic()
        tokenizer, base = load_classifier("1.7B", "cuda")
        if rows is None:
            rows = encode(cases, tokenizer)
        model = PeftModel.from_pretrained(base, folder, is_trainable=False).eval()
        print(f"Scoring {key} on {len(rows)} prompts")
        values = score(model, rows, "cuda", torch.bfloat16)
        payload = dict(run=key, adapter=locks[key], suite=digest(DATA / "pairs.jsonl"),
                       seconds=time.monotonic() - start, scores=values.tolist())
        temp = target.with_suffix(".part")
        temp.write_text(json.dumps(payload, allow_nan=False))
        os.replace(temp, target)
        print(f"Saved {key} in {payload['seconds']:.1f}s")
        del model, base
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
