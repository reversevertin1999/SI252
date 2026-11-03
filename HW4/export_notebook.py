"""Export the executed HW4 notebook to a PDF with code, output and attachments.

Requires Pandoc, latexmk/TeX Live, and pypdf. Run from any directory:
    python export_notebook.py

The reviewed LaTeX representation of unchanged report cells is retained to
preserve mathematical typography. Edited Markdown cells are converted by
Pandoc instead; the hash check prevents a stale report from being exported.
"""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parent


def text_value(value):
    return "".join(value) if isinstance(value, list) else value


def main():
    notebook_path = ROOT / "HW4_solution.ipynb"
    notebook = json.loads(notebook_path.read_text())
    build = ROOT / "build/notebook"
    build.mkdir(parents=True, exist_ok=True)
    for name, record in notebook["metadata"]["hw4_bundle"].items():
        path = (build / name).resolve()
        if not path.is_relative_to(build.resolve()):
            raise ValueError(f"Invalid bundled path: {name}")
        payload = base64.b64decode(record["base64"])
        assert hashlib.sha256(payload).hexdigest() == record["sha256"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    preamble = notebook["metadata"]["hw4_pdf_preamble"]
    preamble += r"""
\usepackage{fvextra}
\usepackage{upquote}
\DefineVerbatimEnvironment{NotebookOutput}{Verbatim}{fontsize=\footnotesize,breaklines=true,breakanywhere=true,tabsize=4}
\newcommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
"""
    output = [preamble]
    number = 0
    for index, cell in enumerate(notebook["cells"]):
        source = text_value(cell["source"])
        if cell["cell_type"] == "markdown":
            record = cell["metadata"].get("hw4_pdf")
            if record and hashlib.sha256(source.encode()).hexdigest() == record["markdown_sha256"]:
                output.append(record["latex"])
            else:
                # The source-code appendix has plain headings and prose. This
                # fallback also makes edited Markdown cells export their edits.
                for name, data in cell.get("attachments", {}).items():
                    image_path = build / (f"cell-{index}-" + name)
                    image_path.write_bytes(base64.b64decode(data["image/png"]))
                    source = source.replace("attachment:" + name, image_path.name)
                converted = subprocess.run(["pandoc", "-f", "markdown+tex_math_dollars", "-t", "latex", "--wrap=none"],
                                           input=source, text=True, capture_output=True, check=True).stdout
                # Unicode punctuation in appendix headings is normalized for
                # the original pdfLaTeX report preamble.
                converted = converted.replace("–", "--").replace("—", "---")
                output.append(converted)
        elif cell["cell_type"] == "code":
            if cell.get("execution_count") is None:
                raise ValueError(f"Cell {index} has not been executed.")
            number += 1
            path = build / f"input-{number:02}.txt"
            path.write_text(source)
            output.append(rf"\Needspace{{5\baselineskip}}\par\medskip\textbf{{In [{cell['execution_count']}]}}\par\smallskip")
            output.append(rf"\VerbatimInput[fontsize=\footnotesize,breaklines=true,breakanywhere=true,tabsize=4]{{{path.name}}}")
            for k, item in enumerate(cell.get("outputs", [])):
                if item["output_type"] == "error":
                    raise ValueError(f"Cell {index} contains an execution error.")
                value = item.get("text") if item["output_type"] == "stream" else item.get("data", {}).get("text/plain")
                if value:
                    path = build / f"output-{number:02}-{k}.txt"
                    path.write_text(text_value(value))
                    output.append(r"\par\smallskip\textit{Output:}\par")
                    output.append(rf"\VerbatimInput[fontsize=\footnotesize,breaklines=true,breakanywhere=true]{{{path.name}}}")
                if "image/png" in item.get("data", {}):
                    path = build / f"output-{number:02}-{k}.png"
                    path.write_bytes(base64.b64decode(text_value(item["data"]["image/png"])))
                    output.append(rf"\includegraphics[width=\textwidth]{{{path.name}}}")
    output.append(r"\end{document}")
    tex = build / "HW4_solution.tex"
    tex.write_text("\n\n".join(output))
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", tex.name]
    with (build / "build-output.txt").open("w") as log:
        result = subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"PDF compilation failed; see {build / 'build-output.txt'}")

    reader = PdfReader(build / "HW4_solution.pdf")
    writer = PdfWriter(clone_from=reader)
    writer.add_attachment(notebook_path.name, notebook_path.read_bytes())
    for name, record in notebook["metadata"]["hw4_bundle"].items():
        if name.endswith((".csv", ".json", "requirements.txt")):
            writer.add_attachment(name, base64.b64decode(record["base64"]))
    writer.add_metadata({"/Title": "SI252 Homework 4 — Solution, Code and Results",
                         "/Author": "jiang ye (2026133019)"})
    target = ROOT / "HW4_solution.pdf"
    with target.open("wb") as handle:
        writer.write(handle)
    # Read back the saved file, including the exact attached notebook bytes.
    exported = PdfReader(target)
    assert exported.attachments[notebook_path.name][0] == notebook_path.read_bytes()
    print(f"Exported {target.name}: {len(exported.pages)} pages; "
          f"{len(exported.attachments)} attached files; {number} executed code cells.")


if __name__ == "__main__":
    main()
