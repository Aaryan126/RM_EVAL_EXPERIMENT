"""Build the private SoC upload. No network access or job submission."""

import hashlib

from build_training_notebook import INPUTS
from nscc.pack import pack

FILES = [*INPUTS, "soc/setup.sh", "soc/train.sbatch"]


if __name__ == "__main__":
    archive = pack(files=FILES, target="soc")
    print(archive)
    print(hashlib.sha256(archive.read_bytes()).hexdigest())
