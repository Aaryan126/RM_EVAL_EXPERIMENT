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
                    r"^(Probe passed|Already completed|Starting [AB] |[AB] [0-9]+/|[AB] \||[AB] checkpoint saved)",
                    line,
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
    """Require a free account before and after requesting the standard T4."""
    fields = (
        r"Current balance: (\d+\.\d+) compute units",
        r"Usage rate: (\d+\.\d+)/hr",
        r"Active assignments: (\d+)",
    )
    lines = [line.strip() for line in status.splitlines() if line.strip()]
    if len(lines) != len(fields):
        raise RuntimeError("Could not verify usage. Check colab usage in Terminal.")
    values = []
    for pattern, line in zip(fields, lines, strict=True):
        match = re.fullmatch(pattern, line)
        if not match:
            raise RuntimeError(f"Unrecognized Colab field for {pattern.split(':')[0]}.")
        values.append(match[1])
    balance, rate, count = values
    # Colab reports the T4's unit rate even on a zero-balance free account.
    # https://research.google.com/colaboratory/faq.html#resource-limits
    allowed_rates = {"0.00", "1.32"} if active else {"0.00"}
    if balance != "0.00" or rate not in allowed_rates:
        raise RuntimeError(f"Free GPU required. Colab reported {balance} units and {rate}/hr.")
    # A newly assigned T4 can be ready before the usage summary lists it.
    if int(count) > active:
        raise RuntimeError(f"Expected at most {active} active sessions. Colab reported {count}.")
    return f"Colab reports {balance} units, {rate}/hr and {count} active sessions."


def verify_free_account(active):
    try:
        summary = check_usage(colab("usage", capture=True), active)
    except RuntimeError as error:
        progress(str(error))
        raise
    progress(summary)


def launch():
    notebook, inputs = build()
    name = "qwen17-" + uuid.uuid4().hex[:10]
    FOLDER.mkdir(exist_ok=True, parents=True)
    archive = FOLDER / "qwen17-ab.zip"
    partial = archive.with_suffix(".part")
    verify_free_account(active=0)
    progress(f"Requesting a standard T4 for {name}. Keep Terminal open.")
    colab("new", "-s", name, "--gpu", "T4")
    try:
        verify_free_account(active=1)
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
