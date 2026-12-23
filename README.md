# Qwen3 reward model experiments

Train a small reward model that gives **one score to a prompt and an answer**. Start with Qwen3-1.7B, compare training recipes on separate validation data, and evaluate a locked model on RewardBench 2. Qwen3-4B is reserved for later.

The Mac prepares data and compares downloaded results. GPU jobs use free allocations on NUS School of Computing (SoC) Slurm. The user submits jobs from their own account.

This is a research repository. A fresh checkout contains code, tests and version manifests. Training data, model weights, checkpoints, result archives and personal cluster instructions stay outside Git.

## How it works

A sequence classification head returns a single score for each prompt and answer. Higher scores indicate a preferred answer when comparing candidates for the same prompt. LoRA adapters and the scoring head train while the original Qwen3 weights stay fixed.

For example, if a budget is $20 and three items cost $18, $20 and $21, the first two answers are valid. The training objective ranks valid answers above invalid ones. Some experiments also test how to handle several equally valid answers.

```mermaid
flowchart LR
    A[Sources and overlap checks] --> B[Prompt grouped splits]
    B --> C[Train on a free GPU]
    C --> D[Compare on validation]
    D --> E[Lock a model]
    E --> F[RewardBench 2]
```

**Keep RewardBench 2 for final evaluation.** Its prompt text is used to screen for overlap. Its labels must stay out of training, tuning and model selection.

## Repository map

Scripts stay at the repository root because existing jobs and archive manifests depend on these paths.

| Task | Main files |
| --- | --- |
| Download and verify pinned assets | [prepare.py](prepare.py), [assets.json](assets.json) |
| Check a model returns finite scores | [smoke.py](smoke.py) |
| Audit sources and build the original pilot | [audit_candidates.py](audit_candidates.py), [candidates.json](candidates.json), [build_pilot.py](build_pilot.py) |
| Screen overlap and check labels | [prompt_screen.py](prompt_screen.py), [screen_pairs.py](screen_pairs.py), [label_checks.py](label_checks.py) |
| Train adapters and the scoring head | [train_ab.py](train_ab.py), [ranking.py](ranking.py) |
| Build private GPU uploads | [build_soc.py](build_soc.py), [build_training_notebook.py](build_training_notebook.py) |
| Run SoC batch jobs | [soc/](soc/) |
| Build validation and experiment inputs | `build_*.py`, [ties_suite.py](ties_suite.py) |
| Score saved adapters | `evaluate_*.py` |
| Verify exports and compare runs | `compare_*.py` |
| Audit data and review errors | `audit_*.py`, `review_*.py` |
| Check behavior on small examples | `test_*.py` |
| Evaluate a locked benchmark candidate | [benchmark_a.py](benchmark_a.py), [checked_eval.py](checked_eval.py) |

The original pilot uses Skywork v0.2, Tülu 3, HelpSteer3 and original questions checked by code. It has 17,900 training prompts and 2,100 validation prompts. Keep all answers to the same prompt together. Source revisions and checksums live in the manifests. Review each source's terms before redistribution or model release.

## Local setup

Use Python 3.12. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
```

For a **fresh checkout**, fetch and verify the pinned assets:

```sh
python prepare.py
python smoke.py
```

The download includes Qwen3-1.7B weights, Qwen3-4B metadata and tokenizer, the benchmark and the official evaluator. Allow space for several GB. The smoke test uses two made-up answers and an untrained scoring head; it checks the implementation, not answer quality. CPU is the default on the Mac.

If the files are already present, verify them without downloading:

```sh
python prepare.py --offline
```

To build the **original pilot in a fresh workspace**, download the pinned preference sources, then build:

```sh
python audit_candidates.py --download
python build_pilot.py
```

`build_pilot.py` rewrites `data/pilot/`. Run it only when deliberately preparing data. Later experiment builders also write files and may require earlier local data or result archives. A fresh checkout alone cannot reproduce every later comparison.

## Experiments and GPU jobs

The baseline A learns pairwise rankings. Other recipes compare losses, adapter ranks, data additions and repeated training. Current development tests a larger data mix with matched seeds and tracks human preference agreement alongside budget questions and independent Ties validation. Repeats of K at seeds 43 and 44 are the current approved scope; L repeats are deferred.

For an existing run, use its original package, scripts and working directory. Preserve input hashes and checkpoints when resuming. Keep older exports for matched comparisons. Do not rebuild or replace a running experiment's inputs as part of setup.

The [SoC scripts](soc/) run under Slurm. The original A/B packer is:

```sh
python build_soc.py
```

It writes `outputs/soc/qwen17.tar.gz` and prints its SHA-256. It packages existing pilot inputs and code locally; it does not upload or submit a job. Later experiments have their own builders, including [build_scale_repeats.py](build_scale_repeats.py) for K repeats. These also write packages, so reuse prepared archives for ongoing runs.

Cluster access details and submission commands are kept in the local `SOC.md` and `RUNBOOK.md`. They are intentionally absent from a fresh checkout. Use an authorized free allocation and submit jobs yourself.

The earlier Colab path remains available through [run_colab.py](run_colab.py) and [build_training_notebook.py](build_training_notebook.py). Use a free account with zero compute units. Rebuild its notebook and matching ZIP together when their embedded inputs change.

## Checks

Run the local test suite from the repository root:

```sh
python -m unittest discover -v
```

Tests use small examples and stand-ins for cluster commands. They do not submit Slurm jobs or verify live GPU execution. Some checks use the pinned local assets, so prepare those first.

For the SoC packer and its simulated batch workflow only:

```sh
python -m unittest -v test_soc
```

## Local files and project notes

| Path | Contents |
| --- | --- |
| `data/` | Downloaded sources, frozen splits and validation suites |
| `models/` | Pinned base models and tokenizers |
| `checkpoints/` | Local model checkpoints |
| `outputs/` | Prepared private upload packages and generated notebooks |
| `results/` | Downloaded exports, logs and comparison reports |
| `.work/` | Personal launchers, caches and working files |
| `vendor/` | Verified upstream evaluator; regenerated from its archive |

These directories are ignored by Git. Keep their existing paths when working with ongoing experiments.

The local notes organize the research: `PLAN.md` holds the current goal; `EXPERIMENTS.md` records attempts and timing; `RESULTS.md` separates validation from benchmark results; `DATASET.md` and `DATA.md` record data decisions and audits; `IMPLEMENTATION.md` records checks and limitations; `JOURNEY.md` preserves decisions; `RESEARCH.md` holds proposals; and `RUNBOOK.md` holds working commands. `AGENTS.md` contains project editing rules. These notes stay local; this README is the shared entry point.

Ask before publishing a model, posting results or contacting maintainers.
