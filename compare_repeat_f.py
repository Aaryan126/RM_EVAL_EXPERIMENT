"""Compare F and A within each seed. Keep repeated questions together across seeds."""

import json
from zipfile import ZipFile

import numpy as np

from compare_ab import read_arm
from compare_phase2 import measurements
from evaluate_phase2 import check_config, suites, validate
from prepare import ROOT, digest

SEEDS = (42, 43, 44)


def load_seed(folder, seed, expected):
    report, cases, groups, _, baseline = suites(seed)
    control = folder / ("qwen17-ab.zip" if seed == 42 else "ranks-43-44.zip")
    result = folder / ("phase2-FG.zip" if seed == 42 else f"repeat-F-{seed}.zip")
    for path in (control, result):
        if digest(path) != path.with_suffix(".zip.sha256").read_text().split()[0]:
            raise ValueError(f"Checksum mismatch at {path}")
    values = {}
    with ZipFile(control) as prior, ZipFile(result) as archive:
        for arm in ("A", "F"):
            hashes = {
                "train": report["pilot"] if arm == "A" else report["FG"]["sha256"],
                "validation": report["validation"]["sha256"],
            }
            prefix = f"{seed}/" if seed != 42 and arm == "A" else ""
            cfg, _, files = read_arm(prior if arm == "A" else archive, arm, expected, hashes, prefix)
            info = json.loads(files["metrics.json"])
            adapter = {key: info["files"][key] for key in baseline}
            if arm == "A":
                if adapter != baseline or cfg["seed"] != seed:
                    raise ValueError(f"Wrong control for {seed}")
                original = cfg
            else:
                check_config(cfg, arm, report, seed)
                for key, value in original.items():
                    if key not in ("code", "train_sha256") and cfg[key] != value:
                        raise ValueError(f"Unmatched {key} for seed {seed}")
            data = json.loads(archive.read(f"{arm}/checks.json"))
            validate(data, arm, adapter, report)
            rates, composite = measurements(files, data, cases, groups)
            rates["Ties composite"] = np.array([composite / 100])
            values[arm] = rates
    return values, cfg["code"]


def report_text(runs):
    lines = [
        "# F vs A across three matched seeds",
        "",
        "Each seed shows A → F. Differences are F minus A in points.",
        "95% intervals resample prompts 10,000 times with seeds fixed.",
        "",
        "| Measure | 42 | 43 | 44 | Mean A | Mean F | Difference | 95% interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rng = np.random.default_rng(42)
    for key in runs[42]["A"]:
        scores = np.array([[runs[s][a][key] for a in "AF"] for s in SEEDS], dtype=float) * 100
        cells = [f"{a:.2f} → {f:.2f}" for a, f in scores.mean(axis=-1)]
        a, f = scores.mean(axis=(0, 2))
        interval = "—"
        if key != "Ties composite":
            delta = (scores[:, 1] - scores[:, 0]).mean(axis=0)
            levels, counts = np.unique(delta, return_counts=True)
            draws = rng.multinomial(len(delta), counts / len(delta), size=10000)
            lo, hi = np.percentile(draws @ levels / len(delta), [2.5, 97.5])
            interval = f"[{lo:+.2f}, {hi:+.2f}]"
        cells.extend([f"{a:.2f}", f"{f:.2f}", f"{f - a:+.2f}", interval])
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare(folder=ROOT / "results/soc"):
    with (ROOT / "data/pilot/validation.jsonl").open() as stream:
        expected = {
            r["prompt_id"]: (r["pool"], len(r["chosen"]), len(r["rejected"]))
            for r in map(json.loads, stream)
        }
    runs = {}
    for seed in SEEDS:
        runs[seed], code = load_seed(folder, seed, expected)
        if seed == 42:
            original = code
        elif code != original:
            raise ValueError("F trainer changed across seeds")
    text = report_text(runs)
    (folder / "repeat-F.md").write_text(text)
    return text


if __name__ == "__main__":
    print(compare())
