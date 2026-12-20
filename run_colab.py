"""Run the private notebook on a free T4 from a signed-in Mac Terminal."""

import os
import re
import shutil
import subprocess
import uuid

from build_training_notebook import ROOT, build
from compare_ab import compare

FOLDER = ROOT / "results/qwen17-ab"


def progress(message):
    print(message, flush=True)
    with (FOLDER / "progress.log").open("a") as stream:
        print(message, file=stream)


def colab(*args, capture=False):
    binary = ROOT / ".work/cli/bin/colab"
    command = [binary] if binary.exists() else ["colab"]
    # An optional local launcher can handle network settings specific to this Mac.
    if launcher := os.environ.get("COLAB_LAUNCHER"):
        command = [launcher]
    if not shutil.which(str(command[0])):
        raise RuntimeError("Install google-colab-cli and sign in with colab usage first.")
    if args[0] == "exec":
        # Save training updates only. Login and Drive prompts stay in the user's Terminal.
        with subprocess.Popen(
            [*command, *args], cwd=ROOT, text=True, stdout=subprocess.PIPE
        ) as job:
            for line in job.stdout:
                if re.match(
                    r"^(Probe passed|Already completed|Starting [AB] |[AB] [0-9]+/|[AB] \|)", line
                ):
                    progress(line.strip())
                else:
                    print(line, end="", flush=True)
            if job.wait():
                raise RuntimeError("Colab execution failed. Check Terminal for the failed cell.")
        return
    return subprocess.run(
        [*command, *args],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stdin=subprocess.DEVNULL if capture else None,
    ).stdout


def check_usage(status, active):
    """Refuse a balance, a charge, an unexpected assignment or an unknown CLI format."""
    expected = [
        "Current balance: 0.00 compute units",
        "Usage rate: 0.00/hr",
        f"Active assignments: {active}",
    ]
    if status.strip().splitlines() != expected:
        raise RuntimeError(
            f"Expected a free account with zero units, zero usage and {active} active sessions. "
            "Check colab usage in Terminal."
        )


def launch():
    notebook, inputs = build()
    name = "qwen17-" + uuid.uuid4().hex[:10]
    FOLDER.mkdir(exist_ok=True, parents=True)
    archive = FOLDER / "qwen17-ab.zip"
    partial = archive.with_suffix(".part")
    check_usage(colab("usage", capture=True), active=0)
    progress(f"Requesting a standard T4 for {name}. Keep Terminal open.")
    colab("new", "-s", name, "--gpu", "T4")
    try:
        check_usage(colab("usage", capture=True), active=1)
        progress("Connecting Drive for checkpoints.")
        colab("drivemount", "-s", name)
        progress("Uploading the pilot.")
        chunk = FOLDER / f"{name}.part"
        with inputs.open("rb") as stream:
            for i in range(2):
                chunk.write_bytes(stream.read((inputs.stat().st_size + 1) // 2))
                colab("upload", "-s", name, chunk, f"qwen17-input.{i}")
                chunk.unlink()
        progress("Running the probe and both experiments.")
        colab("exec", "-s", name, "-f", notebook, "--env", "QWEN17_CLI=1", "--timeout", "0")
        progress("Downloading adapters and validation results.")
        with partial.open("wb") as stream:
            for i in range(8):
                colab("download", "-s", name, f"qwen17-ab.{i}", chunk)
                stream.write(chunk.read_bytes())
                chunk.unlink()
    finally:
        progress(f"Stopping {name}.")
        colab("stop", "-s", name)
    print(compare(partial, FOLDER))
    partial.replace(archive)
    progress("Comparison complete.")


if __name__ == "__main__":
    launch()
