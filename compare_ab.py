"""Import downloaded Colab results and compare both arms on the same local validation prompts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from ranking import metrics

ROOT = Path(__file__).resolve().parent
FILES = [
    "metrics.json",
    "scores.jsonl",
    "loss.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]


def export_runs(folder, output):
    with ZipFile(output, "w", ZIP_STORED) as archive:
        for arm in ("A", "B"):
            for name in FILES:
                archive.write(folder / arm / name, f"{arm}/{name}")


def read_arm(archive, arm, expected, hashes, prefix=""):
    files = {f: archive.read(f"{prefix}{arm}/{f}") for f in FILES}
    report = json.loads(files["metrics.json"])
    config = report["config"].copy()
    penalty = 0.1 if arm == "B" else 0.0
    if arm not in tuple("ABCDEFGHIJKL") or config.pop("arm") != arm or config.pop("penalty") != penalty:
        raise ValueError(f"{arm}: wrong arm or loss")
    updates = {"H": 579, "I": 579, "J": 579, "K": 1119, "L": 1120}.get(arm, 560)
    if not report["reload_verified"] or report["updates"] != updates:
        raise ValueError(f"{arm}: training or reload check incomplete")
    for name in FILES[1:]:
        if hashlib.sha256(files[name]).hexdigest() != report["files"][name]:
            raise ValueError(f"{arm}: bad checksum for {name}")
    if any(config[k + "_sha256"] != v for k, v in hashes.items()):
        raise ValueError(f"{arm}: different local data")
    predictions = [json.loads(line) for line in files["scores.jsonl"].splitlines()]
    seen = set()
    for row in predictions:
        key = row["id"]
        shape = (row["pool"], len(row["chosen"]), len(row["rejected"]))
        if key in seen or expected.get(key) != shape:
            raise ValueError(f"{arm}: unexpected validation group")
        if not all(math.isfinite(x) for x in row["chosen"] + row["rejected"]):
            raise ValueError(f"{arm}: invalid reward")
        seen.add(key)
    if seen != set(expected) or metrics(predictions) != report["metrics"]:
        raise ValueError(f"{arm}: incomplete or inconsistent metrics")
    return config, report["metrics"], files


def compare(path, output, pilot=ROOT / "data/pilot"):
    hashes = {
        k: hashlib.sha256((pilot / f"{k}.jsonl").read_bytes()).hexdigest()
        for k in ("train", "validation")
    }
    with (pilot / "validation.jsonl").open() as stream:
        expected = {
            r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
            for r in map(json.loads, stream)
        }
    with ZipFile(path) as archive:
        if any(item.file_size > 160 * 1024**2 for item in archive.infolist()):
            raise ValueError("Unexpected file size")
        runs = {arm: read_arm(archive, arm, expected, hashes) for arm in ("A", "B")}
    if runs["A"][0] != runs["B"][0]:
        raise ValueError("Settings, data or initialization differ")
    for arm, (_, _, files) in runs.items():
        folder = output / arm
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (folder / name).write_bytes(content)

    def flatten(result):
        return {"pair_accuracy": result["pair_accuracy"], **result["ties"], **result["by_pool"]}

    a, b = (flatten(runs[k][1]) for k in ("A", "B"))
    lines = [
        "# Local validation comparison",
        "",
        "Rates are percentages. Changes in rates are percentage points. Gap and spread use raw scores.",
        "",
        "| Measure | A | B | B minus A |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in a:
        scale = 1 if key in ("mean_spread", "mean_gap") else 100
        lines.append(
            f"| {key} | {a[key] * scale:.3f} | {b[key] * scale:.3f} | {(b[key] - a[key]) * scale:+.3f} |"
        )
    text = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, default=Path.home() / "Downloads/qwen17-ab.zip"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/qwen17-ab")
    args = parser.parse_args()
    print(compare(args.archive, args.output))
