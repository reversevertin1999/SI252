"""Execute all notebook cells in a fresh kernel and checkpoint their outputs."""
from pathlib import Path
import json
import os
import sys
import time
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / "HW6_Submission.ipynb"
kernel_root = Path("/tmp/hw6-notebook-kernel")
specdir = kernel_root / "kernels/hw6-python"
specdir.mkdir(parents=True, exist_ok=True)
(specdir / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "HW6 Python", "language": "python"}))
os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
nb = nbformat.read(path, as_version=4)
start = time.monotonic()


def checkpoint(cell, cell_index, **kwargs):
    nbformat.write(nb, path)
    if cell.cell_type == "code":
        print(f"{time.monotonic()-start:7.1f}s cell {cell_index}: "
              f"{cell.metadata.get('hw6_label', '')}", flush=True)


client = NotebookClient(nb, timeout=3600, kernel_name="hw6-python",
                        resources={"metadata": {"path": str(root)}},
                        on_cell_executed=checkpoint, allow_errors=False)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
print(f"Completed all cells in {time.monotonic()-start:.1f}s", flush=True)
