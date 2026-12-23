"""Reuse the seed 42 package. Only the exporter and Slurm script may change."""

import hashlib
import tarfile

from build_scale import ROOT, UPLOAD, digest, package

ORIGINAL = "4b77472191b465c474503e4bf10402e3d10ec8bf2b2a138f98ec7e6f3a105584"


def build():
    folder = ROOT / "outputs/soc"
    original = folder / "scale.tar.gz"
    if digest(original) != ORIGINAL:
        raise ValueError("Expected the original seed 42 SoC archive")
    with tarfile.open(original) as archive:
        if sorted(archive.getnames()) != sorted(UPLOAD):
            raise ValueError("Changed scale file list")
        for name in UPLOAD:
            if name in ("evaluate_phase4b.py", "soc/scale.sbatch"):
                continue
            with archive.extractfile(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest(ROOT / name):
                    raise ValueError(f"Changed since seed 42: {name}")
    files = [name for name in UPLOAD if name not in ("soc/scale.sbatch", "data/scale/L.jsonl")]
    package([*files, "soc/repeat_scale.sbatch"], folder / "repeat-k.tar.gz")


if __name__ == "__main__":
    build()
