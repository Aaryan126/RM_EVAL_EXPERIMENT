"""Prepare and score a locked checkpoint. Run from the evaluation directory."""
import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from zipfile import ZipFile

from prepare import ASSETS, SUBSETS, check_benchmark, digest, fetch

FOLDERS = {"A": Path("../runs/A"), "C1": Path("../rank64/runs/C"),
           "F1": Path("../phase2/runs/F")}
ADAPTERS = {
    "F1": {
        "adapter_model.safetensors": "f50b474e13ae0eed356c0eed24d9dfaaaa122291dd33c8dca7b9d24e5c3a531a",
        "adapter_config.json": "f106c570c7bcad043b720876aa2019813b5f5a90ebec02487ee037c816fa3c44",
    },
    "C1": {
        "adapter_model.safetensors": "c397a489c6a154b2a72b93acafb1289e083a44fdc30805c3420129bc0dbdfde6",
        "adapter_config.json": "15b0c0958ad82d4ef812011f4c708a28e7d06ff5c211be107d4d390e5478cf0f",
    },
    "A": {
        "adapter_model.safetensors": "6f2292a90591eb1c32691d1e4758dae7d8dfac5288f5c5ac4ccc7927d49ecd6b",
        "adapter_config.json": "40551730b4446d87b3994887a2aac1651ebac3c0feeccb199377a61fcf87fd67",
    },
}


def verify_adapter(folder, candidate="A"):
    for name, expected in ADAPTERS[candidate].items():
        if digest(folder / name) != expected:
            raise ValueError(f"File does not match locked {candidate}: {folder / name}")


def pack(candidate):
    if candidate == "F1":
        # F stays in its original export on the Mac. The cluster already has the adapter.
        with ZipFile("results/soc/phase2-FG.zip") as archive:
            for name, expected in ADAPTERS[candidate].items():
                with archive.open(f"F/{name}") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"File does not match locked F1: F/{name}")
    else:
        verify_adapter(Path("results/soc/comparison") / FOLDERS[candidate].name, candidate)
    fetch("benchmark", True)
    check_benchmark()
    files = ["benchmark_a.py", "checked_eval.py", "assets.json", "prepare.py", "smoke.py",
             "soc/setup_eval.sh", "soc/eval.sbatch"]
    for key in ("benchmark", "evaluator"):
        spec = ASSETS[key]
        for name, expected in spec["sha256"].items():
            path = Path(spec["directory"]) / name
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch: {path}")
            files.append(path)
    target = Path(f"outputs/soc/rb2-{candidate}.tar.gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for path in files:
            archive.add(path, recursive=False)
    print(digest(target), target)


def merge_checked(base, folder, inputs, output):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification

    # Check the merge in full precision before the evaluator casts to BF16.
    with torch.inference_mode():
        model = PeftModel.from_pretrained(base.float(), folder).eval()
        expected = model(**inputs).logits
        if not torch.isfinite(expected).all():
            raise ValueError("Nonfinite adapter scores")
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(output, safe_serialization=True)
        restored, info = AutoModelForSequenceClassification.from_pretrained(
            output, local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"] or info["unexpected_keys"]:
            raise ValueError(f"Unexpected merged weights: {info}")
        actual = restored.to(base.device).eval()(**inputs).logits
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.001)


def merge(candidate):
    from smoke import load_classifier

    folder = FOLDERS[candidate]
    verify_adapter(folder, candidate)
    fetch("benchmark", True)
    fetch("1.7B", True)
    tokenizer, base = load_classifier("1.7B", "cuda")
    texts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is two plus two?"},
         {"role": "assistant", "content": answer}], tokenize=False)
        for answer in ("4", "I think it is five.")]
    inputs = tokenizer(texts, padding=True, return_tensors="pt").to(base.device)
    output = Path(f"candidate-{candidate}")
    merge_checked(base, folder, inputs, output)
    tokenizer.save_pretrained(output)
    print(f"Merged {candidate} passed the reload check.")


def parse_scores(log, candidate="A"):
    """Reject partial or duplicate reports before computing the macro mean."""
    scores = {}
    for name, count in SUBSETS.items():
        pattern = "Overall score (.+)" if name == "Ties" else rf"\S+/{count} \((.+)\)"
        matches = re.findall(rf"^{name}: {pattern}$", log, re.MULTILINE)
        if len(matches) != 1 or not 0 <= float(matches[0]) <= 1:
            raise ValueError(f"Missing, duplicate or invalid score for {name}: {matches}")
        scores[name] = 100 * float(matches[0])
    return {"percent": scores, "mean_percent": sum(scores.values()) / len(scores),
            "adapter_sha256": ADAPTERS[candidate]["adapter_model.safetensors"],
            "revisions": {k: ASSETS[k]["revision"] for k in ("1.7B", "evaluator", "benchmark")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "prepare", "merge", "report"])
    parser.add_argument("--candidate", choices=FOLDERS, default="A")
    args = parser.parse_args()
    action, candidate = args.action, args.candidate
    if action == "pack":
        pack(candidate)
    elif action == "prepare":
        verify_adapter(FOLDERS[candidate], candidate)
        fetch("benchmark", True)
        check_benchmark()
        fetch("evaluator", True)
    elif action == "merge":
        merge(candidate)
    else:
        print(json.dumps(parse_scores(Path("scores.log").read_text(), candidate), indent=2))
