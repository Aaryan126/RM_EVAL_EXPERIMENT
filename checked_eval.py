"""Run the pinned Ai2 evaluator with read-only checks around score conversion."""
import json
import math
import runpy
import sys
from pathlib import Path

TOTAL = 8977


def checked_pipeline(base, raw):
    class CheckedPipeline(base):
        def __call__(self, samples, **kwargs):
            output = super().__call__(samples, **kwargs)
            if tuple(output.shape) != (len(samples), 1):
                raise ValueError(f"Unexpected classifier shape at completion {len(raw)}: {output.shape}")
            for value in output.detach().float().cpu().flatten().tolist():
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite classifier logit at completion {len(raw)}: {value}")
                raw.append(value)
            return output

    return CheckedPipeline


def verify_groups(dataset, raw):
    offset = 0
    for row in dataset:
        for score in row["scores"]:
            value = score[0] if isinstance(score, (list, tuple)) else score
            if value is None or not math.isfinite(value):
                raise ValueError(f"Missing or nonfinite grouped score at completion {offset}")
            if offset >= len(raw) or value != raw[offset]:
                raise ValueError(f"Score changed during grouping at completion {offset}")
            offset += 1
    if offset != len(raw):
        raise ValueError(f"Grouped {offset} scores, expected {len(raw)}")


def main():
    import rewardbench

    raw = []
    config = rewardbench.REWARD_MODEL_CONFIG["default_v2"]
    config["pipeline_builder"] = checked_pipeline(config["pipeline_builder"], raw)
    reroll = rewardbench.reroll_and_score_dataset

    def checked_reroll(*args, **kwargs):
        if len(raw) != TOTAL:
            raise ValueError(f"Expected {TOTAL} raw scores, received {len(raw)}")
        Path("raw-scores.json").write_text(json.dumps(raw, allow_nan=False))
        print(f"Verified {TOTAL} finite classifier scores")
        grouped = reroll(*args, **kwargs)
        verify_groups(grouped, raw)
        print(f"Verified {TOTAL} unchanged grouped scores")
        return grouped

    rewardbench.reroll_and_score_dataset = checked_reroll
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
