"""Initialize a scalar Qwen3 classifier and test a padded synthetic batch."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent


def load_classifier(size, device):
    spec = json.loads((ROOT / "assets.json").read_text())[size]
    path = ROOT / spec["directory"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None or not tokenizer.chat_template:
        raise ValueError("Qwen tokenizer must include padding and a chat template")
    dtype = torch.float32 if device == "cpu" else torch.float16
    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True, num_labels=1,
        pad_token_id=tokenizer.pad_token_id, use_cache=False, dtype=dtype,
        output_loading_info=True,
    )
    # Converting from a language model should initialize only the reward head.
    if set(info["missing_keys"]) != {"score.weight"} or info["mismatched_keys"]:
        raise RuntimeError(f"Unexpected loading report: {info}")
    return tokenizer, model.to(device)


@torch.no_grad()
def smoke(size, device):
    torch.manual_seed(42)
    tokenizer, model = load_classifier(size, device)
    model.eval()
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is two plus three?"},
             {"role": "assistant", "content": answer}],
            tokenize=False, add_generation_prompt=False,
        )
        for answer in ("Five.", "The answer is six.")
    ]
    inputs = tokenizer(texts, padding=True, return_tensors="pt").to(device)
    scores = model(**inputs).logits
    if scores.shape != (2, 1) or not torch.isfinite(scores).all():
        raise RuntimeError(f"Invalid rewards: {scores}")
    print(f"PASS Qwen3-{size} | {type(model).__name__} | {device} {model.dtype} | "
          "2 finite scalar logits. Random reward head, no benchmark score.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["1.7B", "4B"], default="1.7B")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    smoke(args.model, device)
