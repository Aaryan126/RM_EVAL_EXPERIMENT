"""Create a reproducible private upload from the pilot and the PBS scripts."""

import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_training_notebook import INPUTS

FILES = [*INPUTS, "nscc/setup.sh", "nscc/run.pbs"]


def pack(root=ROOT, *, files=FILES, target="nscc"):
    output = root / "outputs" / target / "qwen17.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads((root / "data/pilot/report.json").read_text())
    temp = output.with_suffix(".part")
    with (
        gzip.GzipFile(str(temp), "wb", mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w") as archive,
    ):
        for name in files:
            path = root / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected a regular file at {name}")
            with path.open("rb") as source:
                if name.endswith(".jsonl"):
                    if (
                        hashlib.file_digest(source, "sha256").hexdigest()
                        != report[path.stem]["sha256"]
                    ):
                        raise ValueError(f"Pilot checksum mismatch in {name}")
                    source.seek(0)
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                info.mode = 0o600
                archive.addfile(info, source)
    temp.replace(output)
    return output


if __name__ == "__main__":
    print(pack())
