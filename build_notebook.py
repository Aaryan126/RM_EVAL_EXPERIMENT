"""Rebuild the standalone Colab notebook after changing project files."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
cells = []


def cell(kind, source, **metadata):
    item = dict(cell_type=kind, metadata=metadata, source=source.splitlines(True))
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell("markdown", """# Qwen3 reward model · Colab GPU check

Select a GPU under **Runtime → Change runtime type**, then run all cells.
The default downloads about 4.1 GB to temporary runtime storage. Select 4B for about 8.1 GB.
No Drive access or Hugging Face login is needed.

The classifier starts with a random scalar head. This checks two synthetic responses.
RewardBench 2 is held out for final evaluation. There is no training or upload step.""")
cell("code", '''from pathlib import Path
import subprocess
import sys
import torch

size = "1.7B" # @param ["1.7B", "4B"]
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime and rerun this cell.")
print(torch.cuda.get_device_name(), torch.__version__)
work = Path("/content/qwen-rm")
work.mkdir(exist_ok=True)
python = str(work / ".venv/bin/python")

def run(*args):
    subprocess.run(args, cwd=work, check=True)
''')
cell("markdown", "## Project files\nGenerated on the Mac with `python build_notebook.py`. Rebuild after local edits.")
for filename in ("requirements.txt", "assets.json", "prepare.py", "smoke.py"):
    cell("code", f'# @title {filename}\n(work / "{filename}").write_text('
         + repr((root / filename).read_text()) + ')\n', cellView="form")
cell("markdown", "## Install and verify\nUse the runtime’s CUDA build of PyTorch. Verify each download against its pinned SHA-256 hash.")
cell("code", '''run(sys.executable, "-m", "venv", "--system-site-packages", ".venv")
run(python, "-m", "pip", "install", "-q", "-r", "requirements.txt")
run(python, "prepare.py", "--model", size)
''')
cell("markdown", "## Test the classifier\nA pass means the batch returned one finite score per answer. The subprocess releases GPU memory when it exits.")
cell("code", 'run(python, "smoke.py", "--model", size, "--device", "cuda")')
notebook = dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
    "accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
})
(root / "colab.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
