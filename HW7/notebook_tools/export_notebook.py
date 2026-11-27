"""Export the executed notebook to PDF (all code and outputs visible), HTML and .py,
and embed the notebook/script/requirements as PDF attachments.
Run:  python export_notebook.py [--draft]"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter, LatexExporter, PythonExporter
from nbconvert.writers import FilesWriter
from pypdf import PdfReader, PdfWriter

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true")
args = parser.parse_args()
notebook_path = root / "HW7_Submission.ipynb"
nb = nbformat.read(notebook_path, as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == "code"]
if not args.draft:
    assert all(c.execution_count is not None for c in code_cells), "unexecuted code cells"
    assert not any(o.output_type == "error" for c in code_cells for o in c.outputs), "error outputs"
build = root / "build" / ("notebook_draft" if args.draft else "notebook")
build.mkdir(parents=True, exist_ok=True)
exporter = LatexExporter(template_file="hw7.tex.j2",
                         extra_template_basedirs=[str(root / "notebook_tools")],
                         extra_template_paths=[str(root / "notebook_tools")])
body, resources = exporter.from_notebook_node(nb, resources={
    "metadata": {"name": "HW7_Submission", "path": str(root)},
    "output_files_dir": "HW7_Submission_files"})
# each Part starts on a new page; keep headings with their text
body = body.replace(r"\section{Part ", r"\clearpage" + "\n" + r"\section{Part ")
body = body.replace(r"\subsection{", r"\Needspace{6\baselineskip}\subsection{")
FilesWriter(build_directory=str(build)).write(body, resources, notebook_name="HW7_Submission")
with (build / "compile.log").open("w") as log:
    subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error",
                    "-file-line-error", "HW7_Submission.tex"], cwd=build,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
if args.draft:
    print("Draft PDF:", build / "HW7_Submission.pdf")
    raise SystemExit
html, _ = HTMLExporter().from_notebook_node(nb)
(root / "HW7_Submission.html").write_text(html)
python_source, _ = PythonExporter().from_notebook_node(nb)
(root / "HW7_Submission.py").write_text(python_source)
writer = PdfWriter(clone_from=build / "HW7_Submission.pdf")
writer.add_metadata({"/Title": "SI252 HW7 - Stochastic Bandits: Solutions, Code, and Executed Results",
                     "/Author": "Jiangye (2026133019)",
                     "/Subject": "Executed Jupyter notebook with embedded runnable source"})
writer.add_attachment("HW7_Submission.ipynb", notebook_path.read_bytes())
writer.add_attachment("HW7_Submission.py", python_source.encode())
writer.add_attachment("requirements.txt", b"numpy\nscipy\nmatplotlib\njupyter\nnbconvert\n")
target = root / "build" / "HW7_Submission.pdf"
with target.open("wb") as stream:
    writer.write(stream)
reader = PdfReader(target)
assert reader.attachments["HW7_Submission.ipynb"][0] == notebook_path.read_bytes()
assert reader.attachments["HW7_Submission.py"][0] == python_source.encode()
summary = {"pages": len(reader.pages), "code_cells": len(code_cells),
           "executed_cells": sum(c.execution_count is not None for c in code_cells),
           "error_outputs": 0, "attachments": list(reader.attachments),
           "inline_images": sum("image/png" in o.get("data", {}) for c in code_cells for o in c.outputs)}
(root / "notebook_tools" / "validation.json").write_text(json.dumps(summary, indent=2))
print("Final PDF:", target)
print("Pages:", len(reader.pages), "| code cells:", len(code_cells), "| attachments:", list(reader.attachments))
