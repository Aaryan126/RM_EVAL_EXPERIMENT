"""Check packaging and the login guard without contacting a cluster."""

import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from nscc.pack import FILES, ROOT, pack


class ClusterSetup(TestCase):
    def test_unsafe_login_is_rejected_before_ssh(self):
        result = subprocess.run(
            [ROOT / "NSCC.command"], input="-oProxyCommand=bad\n", text=True, capture_output=True
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("NSCC ID", result.stderr)

    def test_bundle_is_repeatable_and_rejects_bad_split(self):
        import hashlib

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
            first = bundle.read_bytes()
            with tarfile.open(bundle) as archive:
                self.assertEqual(archive.getnames(), FILES)
                self.assertTrue(all(member.mode == 0o600 for member in archive))
            self.assertEqual(first, pack(root).read_bytes())
            (root / "data/pilot/train.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Pilot checksum mismatch"):
                pack(root)
            self.assertEqual(first, bundle.read_bytes())

    def test_pbs_needs_scheduler_and_known_arm(self):
        for env in ({}, {"PBS_O_WORKDIR": str(ROOT), "PBS_JOBID": "1", "ARM": "unknown"}):
            result = subprocess.run(
                ["/bin/bash", "nscc/run.pbs"], cwd=ROOT, env=env, capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
