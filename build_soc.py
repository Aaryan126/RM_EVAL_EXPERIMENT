"""Build the private SoC upload. No network access or job submission."""

import gzip
import hashlib
import json
import tarfile
from pathlib import Path

from build_training_notebook import INPUTS

ROOT = Path(__file__).resolve().parent
FILES = [*INPUTS, "soc/setup.sh", "soc/train.sbatch"]


def pack(root=ROOT, *, files=FILES, target="soc"):
    """Package checked pilot inputs without credentials, weights or results."""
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
    archive = pack(files=FILES, target="soc")
    print(archive)
    print(hashlib.sha256(archive.read_bytes()).hexdigest())
