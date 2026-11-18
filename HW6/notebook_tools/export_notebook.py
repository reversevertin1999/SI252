"""Export the actual notebook to PDF, retaining all code and outputs."""
from pathlib import Path
import argparse
import base64
import json
import re
import subprocess
import nbformat
from nbconvert import LatexExporter, HTMLExporter, PythonExporter
from nbconvert.writers import FilesWriter
from pypdf import PdfReader, PdfWriter

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true")
args = parser.parse_args()
notebook_path = root / "HW6_Submission.ipynb"
nb = nbformat.read(notebook_path, as_version=4)
if not args.draft:
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code_cells)
    assert not any(o.output_type == "error" for c in code_cells for o in c.outputs)
    # Put a copy of the actually regenerated pilot figure inside the research
    # note as well as retaining its original code-cell output below the code.
    for cell in nb.cells:
        if cell.metadata.get("hw6_question") == "G2":
            if "attachment:r1_note.png" not in cell.source:
                cell.source = cell.source.replace("**Interpretation.**",
                    "![R1 pilot: first-trajectory state and mode estimates.]"
                    "(attachment:r1_note.png)\n\n**Interpretation.**")
            cell["attachments"] = {"r1_note.png": {"image/png": base64.b64encode(
                (root / "HW6_notebook_output/fig/r1_switch.png").read_bytes()).decode()}}
    nbformat.write(nb, notebook_path)
build = root / "build" / ("notebook_draft" if args.draft else "notebook")
build.mkdir(parents=True, exist_ok=True)
exporter = LatexExporter(template_file="hw6.tex.j2",
                         extra_template_basedirs=[str(root / "notebook_tools")],
                         extra_template_paths=[str(root / "notebook_tools")])
body, resources = exporter.from_notebook_node(nb, resources={
    "metadata": {"name": "HW6_Submission", "path": str(root)},
    "output_files_dir": "HW6_Submission_files"})
body = body.replace(r"\subsection{G2 Research note:", r"\clearpage" + "\n" + r"\subsection{G2 Research note:")
body = body.replace(r"\textbf{End of research note.", r"\clearpage" + "\n" + r"\textbf{End of research note.")
body = body.replace(r"\section{Part G.", r"\clearpage" + "\n" + r"\section{Part G.")
# Allocate enough room for the method names and retain the full synthesis table.
g1start = body.index(r"\subsection{G1 ")
table_start = body.index(r"\begin{longtable}", g1start)
table_end = body.index(r"\end{longtable}", table_start) + len(r"\end{longtable}")
table = body[table_start:table_end]
widths = iter(["0.13", "0.18", "0.15", "0.17", "0.18", "0.19"])
table = re.sub(r"\\real\{0\.\d+\}", lambda _: r"\real{" + next(widths) + "}", table)
body = body[:table_start] + "\\begingroup\\small\n" + table + "\n\\endgroup" + body[table_end:]
FilesWriter(build_directory=str(build)).write(body, resources, notebook_name="HW6_Submission")
with (build / "compile.log").open("w") as log:
    subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error",
                    "-file-line-error", "HW6_Submission.tex"], cwd=build,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
if not args.draft:
    html, _ = HTMLExporter().from_notebook_node(nb)
    (root / "HW6_Submission.html").write_text(html)
    python_source, _ = PythonExporter().from_notebook_node(nb)
    (root / "HW6_Submission.py").write_text(python_source)
    writer = PdfWriter(clone_from=build / "HW6_Submission.pdf")
    writer.add_metadata({"/Title": "SI252 HW6 — Solutions, Code, and Executed Results",
                         "/Author": "Jiangye (2026133019)",
                         "/Subject": "Executed Jupyter notebook with embedded runnable source"})
    writer.add_attachment("HW6_Submission.ipynb", notebook_path.read_bytes())
    writer.add_attachment("HW6_Submission.py", python_source.encode())
    writer.add_attachment("requirements.txt",
                          b"numpy\nscipy\nmatplotlib\nsympy\njupyter\nnbconvert\n")
    target = root / "build/HW6_Submission.pdf"
    with target.open("wb") as stream:
        writer.write(stream)
    reader = PdfReader(target)
    assert reader.attachments["HW6_Submission.ipynb"][0] == notebook_path.read_bytes()
    assert reader.attachments["HW6_Submission.py"][0] == python_source.encode()
    assert reader.attachments["requirements.txt"][0].startswith(b"numpy")
    print("Final PDF:", target)
    print("Pages:", len(reader.pages))
    print("Verified attachments:", list(reader.attachments))
    summary = {"pages": len(reader.pages), "code_cells": len(code_cells),
               "executed_cells": sum(c.execution_count is not None for c in code_cells),
               "error_outputs": 0, "attachments": list(reader.attachments)}
    (root / "notebook_tools/validation.json").write_text(json.dumps(summary, indent=2))
else:
    print("Draft PDF:", build / "HW6_Submission.pdf")
