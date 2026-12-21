"""Score matched prompts on frozen adapters. Save one atomic file per model."""
import gc
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from peft import PeftModel

from evaluate_ties import RUNS, verify_adapter
from prepare import ASSETS, ROOT, digest, fetch
from smoke import load_classifier
from train_ab import LIMIT, predict

DATA = ROOT / "data/phase1"


def read_cases():
    meta = json.loads((DATA / "manifest.json").read_text())
    path = DATA / "cases.jsonl"
    if digest(path) != meta["sha256"] or meta["base"] != ASSETS["1.7B"]["revision"]:
        raise ValueError("Changed validation data or base model")
    cases = list(map(json.loads, path.read_text().splitlines()))
    if [c["kind"] for c in cases] != ["rules"] * 200 + ["length"] * 200:
        raise ValueError("Unexpected Phase 1 layout")
    return cases, meta


def encode(cases, tokenizer):
    rows = []
    for case in cases:
        for prompt in case["prompts"]:
            messages = [[{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}] for answer in case["answers"]]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
            sizes = list(map(len, ids))
            n = 6 if case["kind"] == "rules" else 4
            if len(ids) != n or len(set(map(tuple, ids))) != n or max(sizes) > LIMIT:
                raise ValueError(f"Invalid encoding at prompt {len(rows)}")
            if n == 4 and not (sizes[0] == sizes[1] < sizes[2] == sizes[3]):
                raise ValueError(f"Unmatched answer lengths at prompt {len(rows)}")
            rows.append(dict(id=len(rows), pool=case["kind"], counts=(n, 0),
                             ids=[torch.tensor(x) for x in ids], length=max(sizes)))
    return rows


def validate(payload, key, meta):
    if (payload["run"] != key or payload["adapter"] != meta["adapters"][key]
            or payload["suite"] != meta["sha256"]):
        raise ValueError(f"{key}: wrong run, adapter or suite")
    for field, shape in (("rules", (200, 4, 6)), ("length", (200, 4))):
        scores = np.asarray(payload[field], dtype=float)
        if scores.shape != shape or not np.isfinite(scores).all():
            raise ValueError(f"{key}: missing or nonfinite {field} predictions")


def score(model, rows, device, dtype):
    # Prediction batches are sorted by length. Restore case order before comparing.
    values = [None] * len(rows)
    for result in predict(model, rows, device, dtype):
        values[result["id"]] = result["chosen"]
    if any(v is None for v in values):
        raise ValueError("Incomplete predictions")
    split = sum(r["pool"] == "rules" for r in rows)
    return dict(rules=np.asarray(values[:split]).reshape(-1, 4, 6).tolist(), length=values[split:])


def run():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16 GPU is required")
    fetch("1.7B", True)
    cases, meta = read_cases()
    for key, folder in RUNS.items():
        verify_adapter(Path(folder), meta["adapters"][key])
    output = ROOT / "scores"
    output.mkdir(exist_ok=True)
    rows = None
    for key, folder in RUNS.items():
        path = output / f"{key}.json"
        if path.exists():
            validate(json.loads(path.read_text()), key, meta)
            print("Reusing verified predictions", key)
            continue
        start = time.monotonic()
        tokenizer, base = load_classifier("1.7B", "cuda")
        if rows is None:
            rows = encode(cases, tokenizer)
        model = PeftModel.from_pretrained(base, folder, is_trainable=False).eval()
        print(f"Scoring {key} on {len(rows)} prompts")
        payload = score(model, rows, "cuda", torch.bfloat16)
        payload.update(run=key, suite=meta["sha256"], adapter=meta["adapters"][key],
                       seconds=time.monotonic() - start)
        validate(payload, key, meta)
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(payload, allow_nan=False))
        temp.replace(path)
        print(f"Saved {key} in {payload['seconds']:.1f}s")
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    temp = ROOT / "phase1.zip.part"
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for key in RUNS:
            archive.write(output / f"{key}.json", f"{key}.json")
    temp.replace(ROOT / "phase1.zip")


if __name__ == "__main__":
    run()
