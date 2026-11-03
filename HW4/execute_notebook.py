"""Execute the HW4 notebook with this Python interpreter (nbclient/ipykernel).

Usage: python execute_notebook.py
The full experimental pipeline remains off unless RERUN_FULL is edited to True.
"""
from pathlib import Path
import json
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / "HW4_solution.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    with tempfile.TemporaryDirectory(prefix="hw4_kernel_") as folder:
        spec = Path(folder) / "hw4"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "HW4 Python", "language": "python",
        }))
        manager = KernelManager(kernel_name="hw4", kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]))
        client = NotebookClient(notebook, timeout=3600, km=manager, allow_errors=False)
        try:
            client.execute(cwd=str(ROOT))
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    count = sum(c.cell_type == "code" for c in notebook.cells)
    print(f"Executed and saved {count} code cells without errors.")


if __name__ == "__main__":
    main()
