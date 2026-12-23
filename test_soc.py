"""Run the SoC batch script against small stand-ins. Never submit a job."""

import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_soc import FILES, ROOT, pack

SCRIPT = ROOT / "soc/train.sbatch"


class SocTest(TestCase):
    def test_bundle_is_repeatable_and_rejects_bad_split(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in FILES:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"test")
            digest = hashlib.sha256(b"test").hexdigest()
            (root / "data/pilot/report.json").write_text(
                json.dumps({key: {"sha256": digest} for key in ("train", "validation")})
            )
            (root / "private.key").write_text("never upload")
            bundle = pack(root)
            self.assertEqual(bundle, root / "outputs/soc/qwen17.tar.gz")
            first = bundle.read_bytes()
            with tarfile.open(bundle) as archive:
                self.assertEqual(archive.getnames(), FILES)
                self.assertTrue(all(member.mode == 0o600 for member in archive))
            self.assertEqual(first, pack(root).read_bytes())
            (root / "data/pilot/train.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Pilot checksum mismatch"):
                pack(root)
            self.assertEqual(first, bundle.read_bytes())

    def test_bundle_rejects_missing_file_and_symlink(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            report = root / "data/pilot/report.json"
            report.parent.mkdir(parents=True)
            report.write_text("{}")
            with self.assertRaisesRegex(ValueError, "regular file at prepare.py"):
                pack(root, files=["prepare.py"])
            secret = root / "private.key"
            secret.write_text("never upload")
            (root / "prepare.py").symlink_to(secret)
            with self.assertRaisesRegex(ValueError, "regular file at prepare.py"):
                pack(root, files=["prepare.py"])

    def test_bundle_scope(self):
        self.assertIn("soc/train.sbatch", FILES)
        self.assertIn("soc/setup.sh", FILES)
        self.assertEqual(
            {name for name in FILES if name.startswith("data/")},
            {"data/pilot/train.jsonl", "data/pilot/validation.jsonl", "data/pilot/report.json"},
        )
        for path in ("soc/setup.sh", "soc/train.sbatch"):
            subprocess.run(["bash", "-n", path], cwd=ROOT, check=True)

    def test_reject_login_node(self):
        result = subprocess.run(["bash", SCRIPT], env={}, capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Submit with sbatch", result.stderr)

    def simulate(self, fail):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text(
                """#!/bin/bash
case "${1:-}" in
    -c) exit 0 ;;
    -u) echo "$3" >> order
        if [[ "$3" == "$FAIL" ]]; then exit 3; fi ;;
    *) cat >/dev/null; touch qwen17-ab.zip ;;
esac
"""
            )
            python.chmod(0o700)
            for command in ("nvidia-smi", "flock", "sha256sum"):
                path = root / command
                path.write_text("#!/bin/bash\nexit 0\n")
                path.chmod(0o700)
            env = dict(
                os.environ,
                SLURM_JOB_ID="123",
                SLURM_SUBMIT_DIR=tmp,
                FAIL=fail,
                PATH=f"{tmp}:/usr/bin:/bin",
            )
            result = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, check=False)
            return (
                result.returncode,
                (root / "order").read_text(),
                (root / "qwen17-ab.zip").exists(),
            )

    def test_success(self):
        self.assertEqual(self.simulate(""), (0, "A\nB\n", True))

    def test_failed_a_stops_before_b_or_export(self):
        self.assertEqual(self.simulate("A"), (3, "A\n", False))
