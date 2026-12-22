"""CUDA entry point for the Qwen3-1.7B reward experiments."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from random import Random

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence

from prepare import ASSETS, ROOT, digest
from ranking import metrics, objective
from smoke import load_classifier

SEED = 42
BATCH = 32
LR = 5e-5
PENALTY = {"A": 0.0, "B": 0.1, "C": 0.0, "probe": 0.1}
RANK = {"A": 16, "B": 16, "C": 64, "probe": 16}
PHASE2 = {"D": "DE", "E": "DE", "F": "FG", "G": "FG"}
PHASE4B = ("H", "I", "J", "K", "L")
RANK.update(dict.fromkeys((*PHASE2, *PHASE4B), 16))
PENALTY.update(dict.fromkeys((*PHASE2, *PHASE4B), 0.0))
CONSISTENCY = 0.025
LIMIT = 2048
BUDGET = 4096
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def attach_adapter(base, arm="A", seed=SEED):
    """Seed the head before creating rank-dependent adapters."""
    torch.manual_seed(seed)
    with torch.no_grad():
        base.score.weight.normal_(std=base.config.initializer_range)
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=RANK[arm],
        lora_alpha=2 * RANK[arm],
        lora_dropout=0.05,
        target_modules=TARGETS,
        modules_to_save=["score"],
        bias="none",
    )
    model = get_peft_model(base, config)
    params = trainable(model)
    if not any(".score." in k for k in params) or not any("lora_A" in k for k in params):
        raise RuntimeError("Missing trainable reward head or adapter")
    # GradScaler needs FP32 gradients on trainable parameters, including the head.
    for p in params.values():
        p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def initial_hash(model):
    result = hashlib.sha256()
    for key, value in trainable(model).items():
        result.update(key.encode())
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def tokenize(path, tokenizer, expected):
    """Keep lists intact. Refuse any change to the original chat template or data."""
    if digest(path) != expected["sha256"]:
        raise ValueError(f"Pilot checksum mismatch: {path}")
    encoded = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            messages = [
                [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": answer},
                ]
                for answer in row["chosen"] + row["rejected"]
            ]
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            lengths = [len(x) for x in ids]
            if lengths != row["tokens"] or max(lengths) > LIMIT:
                raise ValueError(f"Tokenization mismatch in {row['origin']}")
            encoded.append(
                {
                    "id": row["prompt_id"],
                    "pool": row["pool"],
                    "counts": (len(row["chosen"]), len(row["rejected"])),
                    "ids": [torch.tensor(x) for x in ids],
                    "length": max(lengths),
                }
            )
    if len(encoded) != expected["prompts"]:
        raise ValueError("Unexpected split size")
    return encoded


def batches(rows, seed=SEED):
    """Shuffle optimizer batches. Sort only within each update to reduce padding."""
    order = list(rows)
    Random(seed).shuffle(order)
    return [
        sorted(order[i : i + BATCH], key=lambda r: -r["length"])
        for i in range(0, len(order), BATCH)
    ]


def training_batches(rows, seed, epochs):
    """Reset the partial batch each epoch. Keep a single global update index for resume."""
    return [group for epoch in range(epochs) for group in batches(rows, seed + epoch)]


def microbatches(group, budget=BUDGET):
    current = []
    sequences = width = 0
    for row in group:
        count = len(row["ids"])
        if current and (
            (sequences + count) * max(width, row["length"]) > budget or len(current) >= 8
        ):
            yield current
            current = []
            sequences = width = 0
        current.append(row)
        width = max(width, row["length"])
        sequences += count
    if current:
        yield current


def forward(model, rows, device, dtype):
    items = [x for row in rows for x in row["ids"]]
    ids = pad_sequence(items, batch_first=True, padding_value=model.config.pad_token_id).to(device)
    lengths = torch.tensor([len(x) for x in items], device=device)
    mask = torch.arange(ids.shape[1], device=device)[None, :] < lengths[:, None]
    with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
        return model(input_ids=ids, attention_mask=mask).logits[:, 0].float()


def prompt_losses(scores, rows, penalty, arm):
    counts = [r["counts"] for r in rows]
    if arm not in ("E", "G"):
        return objective(scores, counts, penalty)
    losses = []
    for row, chunk in zip(rows, scores.split([sum(c) for c in counts]), strict=True):
        good, bad = row["counts"]
        if arm == "E" and good > 1:
            # Equal target mass on each valid answer, zero on the rest.
            loss = torch.logsumexp(chunk.float(), 0) - chunk[:good].float().mean()
        else:
            loss = objective(chunk, [(good, bad)], penalty)[0]
        if arm == "G" and row["pool"] == "equivalent_math":
            if (good, bad) != (2, 2):
                raise ValueError("Expected two equivalent and two wrong answers")
            loss = loss + CONSISTENCY * (chunk[0] - chunk[1]).square()
        losses.append(loss)
    return torch.stack(losses)


def update(model, group, penalty, optimizer, scaler, device, dtype, arm="A"):
    """Accumulate a mean over prompts, including the short final optimizer batch."""
    model.train()
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for rows in microbatches(group):
            scores = forward(model, rows, device, dtype)
            loss = prompt_losses(scores, rows, penalty, arm).sum() / len(group)
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable(model).values(), 1.0)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite loss")
        if not scaler.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradients")
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous:
            return total.item()
    raise FloatingPointError("Repeated FP16 overflows")


def checkpoint(path, model, optimizer, scaler, config, step, history):
    state = {
        "config": config,
        "step": step,
        "history": history,
        "params": {k: v.detach().cpu() for k, v in trainable(model).items()},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "gpu_rng": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
    }
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    os.replace(temp, path)


def should_save(step, total):
    """Make the first update recoverable even on a short free session."""
    return step == 1 or step % 25 == 0 or step == total


def restore(path, model, optimizer, scaler, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if config != state["config"]:
        raise ValueError("Different model, data or run settings. Use a new output folder.")
    params = trainable(model)
    if params.keys() != state["params"].keys():
        raise ValueError("Adapter parameter mismatch")
    with torch.no_grad():
        for key, p in params.items():
            p.copy_(state["params"][key])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"])
    if state["gpu_rng"] is not None:
        torch.cuda.set_rng_state(state["gpu_rng"])
    return state["step"], state["history"]


@torch.inference_mode()
def predict(model, rows, device, dtype):
    model.eval()
    for group in microbatches(sorted(rows, key=lambda r: r["length"])):
        scores = forward(model, group, device, dtype)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite validation rewards")
        values = scores.tolist()
        for row in group:
            a, b = row["counts"]
            yield {
                "id": row["id"],
                "pool": row["pool"],
                "chosen": values[:a],
                "rejected": values[a : a + b],
            }
            values = values[a + b :]


def check_reference(config, reference):
    """Only the adapter size, its initialization and trainer file may differ from A."""
    baseline = reference["config"]
    if baseline["arm"] != "A" or reference["updates"] != 560 or not reference["reload_verified"]:
        raise ValueError("Expected completed experiment A")
    for key in baseline:
        if key not in {"arm", "initial", "trainable", "code"} and baseline[key] != config[key]:
            raise ValueError(f"C differs from A on {key}")
    for name in ("ranking.py", "smoke.py"):
        if baseline["code"][name] != config["code"][name]:
            raise ValueError(f"C differs from A on {name}")


def run(arm, destination, reference=None, seed=SEED):
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a free GPU runtime. CPU training is disabled.")
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pilot = ROOT / "data/pilot"
    data = ROOT / "data/phase2" if arm in PHASE2 else pilot
    split = PHASE2.get(arm, "train")
    if arm in PHASE4B:
        data, split = ROOT / ("data/phase-j" if arm == "J" else "data/phase4b"), arm
    if arm in ("K", "L"):
        data = ROOT / "data/scale"
    report = json.loads((data / "report.json").read_text())
    if report["tokenizer_revision"] != ASSETS["1.7B"]["revision"]:
        raise ValueError("Wrong model revision")
    torch.manual_seed(seed)
    tokenizer, base = load_classifier("1.7B", device)
    model = attach_adapter(base, arm, seed)
    del base
    count = sum(v.numel() for v in trainable(model).values())
    # The 2,048 head weights stay fixed in size as the adapters scale.
    if count != 2048 + RANK[arm] * 1_089_536:
        raise RuntimeError(f"Unexpected trainable parameter count: {count}")
    config = {
        "arm": arm,
        "penalty": PENALTY[arm],
        "seed": seed,
        "batch": BATCH,
        "budget": BUDGET,
        "lr": LR,
        "limit": LIMIT,
        "epochs": 2 if arm == "L" else 1,
        "base": ASSETS["1.7B"]["repo"],
        "revision": report["tokenizer_revision"],
        "train_sha256": report[split]["sha256"],
        "validation_sha256": report["validation"]["sha256"],
        "initial": initial_hash(model),
        "dtype": str(dtype),
        "trainable": count,
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "code": {name: digest(ROOT / name) for name in ("train_ab.py", "ranking.py", "smoke.py")},
    }
    if arm in PHASE2:
        config.update(rank=16, alpha=32, listwise=arm == "E",
                      consistency=CONSISTENCY if arm == "G" else 0.0)
    if arm in PHASE4B:
        config.update(rank=RANK[arm], alpha=2 * RANK[arm])
    if arm == "C":
        config.update(rank=RANK[arm], alpha=2 * RANK[arm])
        check_reference(config, json.loads(reference.read_text()))
    folder = destination / arm
    folder.mkdir(parents=True, exist_ok=True)
    completion = folder / "metrics.json"
    if arm != "probe" and completion.exists():
        if json.loads(completion.read_text())["config"] != config:
            raise ValueError("Completed run uses different settings. Choose a new folder.")
        print(f"Already completed {arm}")
        return
    print(f"{arm} | {torch.cuda.get_device_name()} | {dtype} | {count:,} trainable")
    train = tokenize(data / f"{split}.jsonl", tokenizer, report[split])
    optimizer = torch.optim.AdamW(trainable(model).values(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=128)
    path = folder / "resume.pt"
    if arm == "probe":
        longest = max(train, key=lambda r: r["length"])
        tied = next(r for r in train if r["pool"] == "ties")
        start = time.monotonic()
        loss = update(model, [longest, tied], 0.1, optimizer, scaler, device, dtype)
        checkpoint(path, model, optimizer, scaler, config, 1, [loss])
        expected = initial_hash(model)
        if expected == config["initial"]:
            raise RuntimeError("Probe did not update the model")
        with torch.no_grad():
            next(iter(trainable(model).values())).zero_()
        restore(path, model, optimizer, scaler, config)
        if initial_hash(model) != expected:
            raise ValueError("Probe checkpoint round-trip failed")
        path.unlink()
        print(
            f"Probe passed | longest {longest['length']} tokens | loss {loss:.4f} | "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB | "
            f"{time.monotonic() - start:.1f}s including checkpoint"
        )
        return

    groups = training_batches(train, seed, config["epochs"])
    step, history = restore(path, model, optimizer, scaler, config) if path.exists() else (0, [])
    if len(history) != step or not 0 <= step <= len(groups):
        raise ValueError("Invalid resume position")
    print(f"Starting {arm} at update {step}/{len(groups)}")
    started = time.monotonic()
    tokens = 0
    for index in range(step, len(groups)):
        # Fix dropout per update so restarting or probing cannot shift the comparison.
        torch.manual_seed(seed + index)
        group = groups[index]
        loss = update(model, group, config["penalty"], optimizer, scaler, device, dtype, arm)
        history.append(loss)
        tokens += sum(len(t) for row in group for t in row["ids"])
        done = index + 1
        if done % 10 == 0 or done == 1 or done == len(groups):
            rate = tokens / (time.monotonic() - started)
            print(
                f"{arm} {done}/{len(groups)} | loss {loss:.4f} | {rate:.0f} tokens/s | "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                flush=True,
            )
        if should_save(done, len(groups)) or (arm == "L" and done == len(groups) // 2):
            checkpoint(path, model, optimizer, scaler, config, done, history)
            print(f"{arm} checkpoint saved at update {done}/{len(groups)}", flush=True)
    if initial_hash(model) == config["initial"]:
        raise RuntimeError("No parameter updates")
    validation = tokenize(pilot / "validation.jsonl", tokenizer, report["validation"])
    sample = validation[:6]
    before = list(predict(model, sample, device, dtype))
    model.peft_config["default"].base_model_name_or_path = config["base"]
    model.peft_config["default"].revision = config["revision"]
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    del model, optimizer, scaler, groups, train
    gc.collect()
    torch.cuda.empty_cache()
    _, base = load_classifier("1.7B", device)
    model = PeftModel.from_pretrained(base, folder, is_trainable=False)
    after = list(predict(model, sample, device, dtype))
    for old, new in zip(before, after, strict=True):
        torch.testing.assert_close(
            torch.tensor(old["chosen"] + old["rejected"]),
            torch.tensor(new["chosen"] + new["rejected"]),
            rtol=1e-3,
            atol=1e-3,
        )
    predictions = list(predict(model, validation, device, dtype))
    results = metrics(predictions)
    payload = folder / "scores.jsonl"
    payload.write_text("".join(json.dumps(r) + "\n" for r in predictions))
    (folder / "loss.json").write_text(json.dumps(history))
    hashes = {
        f: digest(folder / f)
        for f in ("adapter_model.safetensors", "adapter_config.json", "scores.jsonl", "loss.json")
    }
    info = {
        "config": config,
        "metrics": results,
        "files": hashes,
        "updates": len(history),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reload_verified": True,
    }
    temp = folder / "metrics.partial"
    temp.write_text(json.dumps(info, indent=2))
    os.replace(temp, completion)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=list(RANK))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED, choices=[42, 43, 44])
    parser.add_argument("--reference", type=Path, help="A metrics.json for the C comparison")
    args = parser.parse_args()
    if (args.arm == "C") != (args.reference is not None):
        parser.error("--reference is required for C only")
    run(args.arm, args.output, args.reference, args.seed)
