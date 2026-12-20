"""Small synthetic checks. No pilot training, Mac GPU or remote access required."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from peft import PeftModel
from transformers import Qwen3Config, Qwen3ForSequenceClassification

from compare_ab import compare, export_runs
from ranking import metrics, objective
from train_ab import (
    attach_adapter,
    batches,
    checkpoint,
    initial_hash,
    microbatches,
    predict,
    restore,
    should_save,
    trainable,
    update,
)


def toy_base():
    torch.manual_seed(90)
    return Qwen3ForSequenceClassification(
        Qwen3Config(
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            head_dim=8,
            intermediate_size=32,
            vocab_size=32,
            num_labels=1,
            pad_token_id=0,
            use_cache=False,
        )
    )


def toy_rows():
    return [
        {
            "id": str(n),
            "pool": "ties" if n == 3 else "instructions",
            "counts": (n, n),
            "ids": [torch.tensor([1, 2, 3 + i] + [10] * (i % 2)) for i in range(n * 2)],
            "length": 4,
        }
        for n in (1, 3)
    ]


class TrainingChecks(TestCase):
    def test_first_update_is_recoverable(self):
        saves = [step for step in range(1, 561) if should_save(step, 560)]
        self.assertEqual(saves, [1, *range(25, 561, 25), 560])

    def test_prompt_weight_and_penalty(self):
        scores = torch.tensor([3.0, 1.0, 1.0, 2.0, 3.0, 0.0, -1.0, -2.0], requires_grad=True)
        counts = [(1, 1), (3, 3)]
        a = objective(scores, counts, 0.0)
        b = objective(scores, counts, 0.1)
        self.assertEqual(a.shape, (2,))
        self.assertEqual(a[0], b[0])
        self.assertAlmostEqual(float((b[1] - a[1]).detach()), 0.1 * 2 / 3, places=6)
        reference = torch.stack(
            [torch.nn.functional.softplus(y - x) for x in scores[2:5] for y in scores[5:]]
        ).mean()
        torch.testing.assert_close(a[1], reference)
        b.mean().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        with self.assertRaises(ValueError):
            objective(scores, [(1, 1)], 0.0)

    def test_batching(self):
        data = toy_rows() * 17
        steps = batches(data)
        self.assertEqual([len(s) for s in steps], [32, 2])
        groups = list(microbatches(steps[0], budget=24))
        self.assertEqual(sum(map(len, groups)), 32)
        self.assertTrue(all(sum(len(r["ids"]) for r in group) * 4 <= 24 for group in groups))

    def test_resume_and_export(self):
        data = toy_rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            model = attach_adapter(toy_base())
            initial = initial_hash(model)
            optimizer = torch.optim.AdamW(trainable(model).values(), lr=0.001)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            loss = update(model, data, 0.1, optimizer, scaler, "cpu", torch.float32)
            self.assertNotEqual(initial, initial_hash(model))
            checkpoint(path, model, optimizer, scaler, {"arm": "B"}, 1, [loss])
            update(model, data, 0.1, optimizer, scaler, "cpu", torch.float32)
            expected = initial_hash(model)
            with self.assertRaises(ValueError):
                restore(path, model, optimizer, scaler, {"arm": "A"})
            self.assertEqual(restore(path, model, optimizer, scaler, {"arm": "B"}), (1, [loss]))
            update(model, data, 0.1, optimizer, scaler, "cpu", torch.float32)
            self.assertEqual(initial_hash(model), expected)
            model.save_pretrained(tmp, save_embedding_layers=False)
            loaded = PeftModel.from_pretrained(toy_base(), tmp)
            self.assertEqual(
                list(predict(model, data, "cpu", torch.float32)),
                list(predict(loaded, data, "cpu", torch.float32)),
            )

    def test_comparison_rejects_wrong_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = [
                {
                    "prompt_id": r["id"],
                    "pool": r["pool"],
                    "chosen": [1] * r["counts"][0],
                    "rejected": [0] * r["counts"][1],
                }
                for r in toy_rows()
            ]
            contents = "".join(json.dumps(row) + "\n" for row in data)
            sha = hashlib.sha256(contents.encode()).hexdigest()
            for split in ("train", "validation"):
                (root / f"{split}.jsonl").write_text(contents)
            for arm in ("A", "B"):
                folder = root / arm
                folder.mkdir()
                scores = [
                    {"id": "1", "pool": "instructions", "chosen": [1], "rejected": [0]},
                    {
                        "id": "3",
                        "pool": "ties",
                        "chosen": [3, 4, 5 if arm == "A" else 4],
                        "rejected": [1, 0, 0],
                    },
                ]
                (folder / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scores))
                for name in ["loss.json", "adapter_model.safetensors", "adapter_config.json"]:
                    (folder / name).write_text("[]")
                meta = {
                    "updates": 560,
                    "reload_verified": True,
                    "config": {
                        "arm": arm,
                        "penalty": 0 if arm == "A" else 0.1,
                        "train_sha256": sha,
                        "validation_sha256": sha,
                    },
                    "files": {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
                    },
                    "metrics": metrics(scores),
                }
                (folder / "metrics.json").write_text(json.dumps(meta))
            archive = root / "example.zip"
            export_runs(root, archive)
            text = compare(archive, root / "results", root)
            self.assertIn("gap_above_spread | 0.000 | 100.000", text)
            (root / "train.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                compare(archive, root / "results", root)


class ColabTest(TestCase):
    def test_free_t4_reports_a_rate_only_after_launch(self):
        from run_colab import check_usage

        live = "Current balance: 0.00 compute units\nUsage rate: 1.32/hr\nActive assignments: 1"
        self.assertIn("1.32/hr", check_usage(live, 1))
        with self.assertRaises(RuntimeError):
            check_usage(live[:-1] + "0", 0)
        for amount in ("0.01", "198.34"):
            with self.assertRaises(RuntimeError):
                check_usage(live.replace("0.00", amount), 1)

    def test_usage_after_assignment(self):
        from run_colab import check_usage

        status = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: "
        for count in ("0", "1"):
            self.assertIn(f"{count} active sessions", check_usage(status + count, 1))
            with self.assertRaisesRegex(RuntimeError, "1.50/hr"):
                check_usage(status.replace("0.00/hr", "1.50/hr") + count, 1)
            with self.assertRaisesRegex(RuntimeError, "198.34 units"):
                check_usage(status.replace("0.00 compute", "198.34 compute") + count, 1)
        with self.assertRaisesRegex(RuntimeError, "reported 2"):
            check_usage(status + "2", 1)

    def test_usage_limits(self):
        from run_colab import check_usage

        free = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
        check_usage(free, 0)
        for status in (
            "",
            free.replace("0.00 compute", "198.34 compute"),
            free.replace("0.00/hr", "1.00/hr"),
            free[:-1] + "1",
        ):
            with self.assertRaises(RuntimeError):
                check_usage(status, 0)

    def test_paid_account_never_requests_vm(self):
        from unittest.mock import patch

        import run_colab

        with (
            TemporaryDirectory() as tmp,
            patch.object(run_colab, "FOLDER", Path(tmp)),
            patch.object(run_colab, "build", return_value=("notebook", "zip")),
            patch.object(
                run_colab,
                "colab",
                return_value="Current balance: 198.34 compute units\nUsage rate: 0.00/hr\nActive assignments: 0",
            ) as cli,
        ):
            with self.assertRaises(RuntimeError):
                run_colab.launch()
            cli.assert_called_once_with("usage", capture=True)

    def test_stop_new_vm_on_error(self):
        from unittest.mock import patch

        import run_colab

        free = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
        with (
            TemporaryDirectory() as tmp,
            patch.object(run_colab, "FOLDER", Path(tmp)),
            patch.object(run_colab, "build", return_value=("notebook", "zip")),
            patch.object(
                run_colab,
                "colab",
                side_effect=[free, None, free[:-1] + "1", RuntimeError("Drive unavailable"), None],
            ) as cli,
        ):
            with self.assertRaisesRegex(RuntimeError, "Drive unavailable"):
                run_colab.launch()
            calls = [c.args for c in cli.call_args_list]
            self.assertEqual(calls[1], ("new", "-s", calls[1][2], "--gpu", "T4"))
            self.assertEqual(calls[-1], ("stop", "-s", calls[1][2]))

    def test_round_trip_transfer_and_comparison(self):
        from unittest.mock import patch

        import run_colab

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "input.zip"
            source.write_bytes(b"odd input")
            uploaded = {}
            active = False

            def fake_cli(command, *args, **kwargs):
                nonlocal active
                if command == "usage":
                    return (
                        "Current balance: 0.00 compute units\n"
                        f"Usage rate: {'1.32' if active else '0.00'}/hr\n"
                        f"Active assignments: {int(active)}"
                    )
                if command == "new":
                    active = True
                elif command == "upload":
                    uploaded[args[-1]] = args[-2].read_bytes()
                elif command == "exec":
                    self.assertEqual(
                        b"".join(uploaded[f"qwen17-input.{i}"] for i in range(2)),
                        source.read_bytes(),
                    )
                elif command == "download":
                    args[-1].write_bytes(args[-2][-1].encode())
                elif command == "stop":
                    active = False

            def check_results(archive, output):
                self.assertFalse(active)
                self.assertEqual(archive.read_bytes(), b"01234567")
                self.assertEqual(output, folder)

            with (
                patch.object(run_colab, "FOLDER", folder),
                patch.object(run_colab, "build", return_value=("notebook", source)),
                patch.object(run_colab, "colab", side_effect=fake_cli),
                patch.object(run_colab, "compare", side_effect=check_results),
            ):
                run_colab.launch()
            self.assertEqual((folder / "qwen17-ab.zip").read_bytes(), b"01234567")
