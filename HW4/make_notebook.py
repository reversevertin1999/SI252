"""Build the self-contained HW4 notebook from the reviewed report and source.

Usage: python make_notebook.py
Requires Pandoc and pdftoppm. Execution/export is a separate, documented step.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pandoc(text, target="markdown+tex_math_dollars+pipe_tables-raw_tex-grid_tables-multiline_tables-simple_tables-fenced_divs-header_attributes-link_attributes"):
    return subprocess.run(
        ["pandoc", "-f", "latex", "-t", target, "--wrap=none"],
        input=text, text=True, capture_output=True, check=True,
    ).stdout.strip()


def numbered_math(text):
    """Preserve the original A.1, A.2, ... equation numbers in MathJax."""
    current_part, number = "", 0
    pattern = r"\\hwpart\{([A-I])\}\{([^}]+)\}|\\begin\{(equation|align)\}(.*?)\\end\{\3\}"

    def replace(match):
        nonlocal current_part, number
        if match[1]:
            current_part, number = match[1], 0
            return match[0]
        env, body = match[3], match[4]
        rows = re.split(r"\\\\\s*", body.strip()) if env == "align" else [body.strip()]
        result = []
        for row in rows:
            if not row.strip():
                continue
            number += 1
            row = re.sub(r"\\label\{[^}]+\}", "", row)
            # Each aligned row has its own original equation number.
            if env == "align":
                row = r"\begin{aligned}" + row + r"\end{aligned}"
            result.append(r"\[" + row + rf"\tag{{{current_part}.{number}}}" + r"\]")
        return "\n".join(result)

    return re.sub(pattern, replace, text, flags=re.S)


def algorithms(text):
    """Translate all four algorithmic environments to readable numbered lists."""
    def replace(match):
        lines = []
        in_items = False
        for line in match[0].splitlines():
            line = line.strip()
            if line.startswith(r"\caption{"):
                lines.append(r"\textbf{Algorithm: " + line[len(r"\caption{"):-1] + "}")
            elif line.startswith(r"\begin{algorithmic}"):
                lines.append(r"\begin{enumerate}")
                in_items = True
            elif line.startswith(r"\end{algorithmic}"):
                lines.append(r"\end{enumerate}")
                in_items = False
            elif in_items:
                line = re.sub(r"\\Comment\{(.*?)\}\s*$", r" (\1)", line)
                line = line.replace(r"\State", r"\item").replace(r"\Return", r"\textbf{Return}")
                if line.startswith(r"\For{"):
                    depth, end = 1, len(r"\For{")
                    while depth:
                        if line[end] == "{":
                            depth += 1
                        elif line[end] == "}":
                            depth -= 1
                        end += 1
                    line = (r"\item \textbf{For} " + line[len(r"\For{"):end-1]
                            + ":" + line[end:])
                elif line == r"\EndFor":
                    line = r"\item \textbf{End for.}"
                lines.append(line)
        return "\n".join(lines)

    return re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", replace, text, flags=re.S)


def main():
    original = (ROOT / "HW-Template.tex").read_text()
    preamble = original.split(r"\begin{document}")[0]
    prefix, body = original.split("    \\textbf{How I organized", 1)
    body = "    \\textbf{How I organized" + body
    body = body.rsplit(r"\end{document}", 1)[0]
    body = body.replace(r"\end{homeworkProblem}", "")
    body = body.replace("that I submit together with the report", "whose complete source is included in the executable cells of Appendix C")
    # Correct the previously identified rounding inconsistency in Table B.1.
    body = body.replace(r"0.0203\pm0.0158", r"0.0202\pm0.0158")
    # Preserve the one-page proposal in this edition as well.
    body = body.replace(r"\hwpart{H}", r"\clearpage" + "\n" + r"\hwpart{H}")
    body = body.replace(r"\hwpart{I}", r"\clearpage" + "\n" + r"\hwpart{I}")
    body = body.replace(r"\par\bigskip{\noindent\Large\textbf{Conclusion}}\par\medskip", r"\section*{Conclusion}")

    aux = (ROOT / "build/HW-Template.aux").read_text()
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux))
    markdown_body = numbered_math(body)
    markdown_body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(" + labels[m[1]] + ")", markdown_body)
    markdown_body = algorithms(markdown_body)

    # Split only at part / appendix boundaries so original LaTeX environments
    # remain balanced. Metadata retains a lossless PDF representation; its hash
    # prevents silently exporting stale LaTeX after editing a Markdown cell.
    split_at = r"(?=(?:\\clearpage\s*)?\\hwpart\{|\\section\*\{)"
    tex_sections = [x for x in re.split(split_at, body) if x.strip() and x.strip() != r"\clearpage"]
    md_sections = [x for x in re.split(split_at, markdown_body) if x.strip() and x.strip() != r"\clearpage"]
    assert len(tex_sections) == len(md_sections)
    cells = []

    def md(source, latex=None, attachments=None):
        cell = {"cell_type": "markdown", "id": f"cell-{len(cells):03}", "metadata": {}, "source": source}
        if latex is not None:
            cell["metadata"]["hw4_pdf"] = {"latex": latex, "markdown_sha256": digest(source)}
        if attachments:
            cell["attachments"] = attachments
        cells.append(cell)

    def code(source, filename=None):
        metadata = {"hw4_source_file": filename} if filename else {}
        cells.append({"cell_type": "code", "id": f"cell-{len(cells):03}", "metadata": metadata,
                      "source": source.rstrip() + "\n", "execution_count": None, "outputs": []})

    title = "# SI252 Reinforcement Learning — Homework 4\n\n**jiang ye · 2026133019**\n\nDue: November 1, 2026, 22:59."
    cover = prefix[len(preamble):].replace(r"\begin{homeworkProblem}", "").replace(r"\solution", "")
    md(title, cover)
    note = """## Notebook edition: reading and reproduction

Parts A–I, the conclusion, and Appendices A–B contain the complete written solution. Appendix C contains the full executable Python source, followed by freshly executed analytical checks and summaries computed from the saved experimental tables. Figures are embedded in the notebook.

Run the code cells from top to bottom in a Python environment with the versions in Appendix A and `ipykernel` installed. The first cell restores the CSV/JSON records and figures embedded in this notebook into a fresh temporary workspace. The subsequent `%%writefile` cells materialize the complete package there. No accompanying source folder is needed.

**Execution record.** The default run recomputes the analytic checks in A, C, E and F and reads the recorded G/I experiments. It does not retrain the models. Set `RERUN_FULL = True` in the reproduction cell to rerun the full training, sampling and figure pipeline (about 40–45 minutes on the recorded machine; other machines may take longer). Checkpoints and large sample arrays are regenerated by that run.

**PDF contents.** Code and saved notebook outputs are printed in the PDF. The exported PDF also embeds this `.ipynb` and the original CSV/JSON tables as file attachments, accessible in a PDF reader that supports attachments. The notebook retains the machine-readable records in its metadata. These attachments preserve the executable files when only a PDF can be uploaded.
"""
    md(note, pandoc_to_latex(note) + "\n\\clearpage\n")

    macros = (r"\newcommand{\dx}{\mathrm{d}x}" + "\n"
              + original[original.index(r"\newcommand{\E}"):original.index("% Part header;")])
    # Custom section commands are expanded explicitly instead of allowing a
    # LaTeX-only heading implementation to disappear in Markdown.
    macros = re.sub(r"\\newcommand\{\\subpart\}.*?\n", "", macros)
    with tempfile.TemporaryDirectory(prefix="hw4_notebook_figures_") as temporary:
        for tex, mdtex in zip(tex_sections, md_sections):
            if r"\hwpart{H}" in tex or r"\hwpart{I}" in tex:
                tex = "\\clearpage\n" + tex
            mdtex = re.sub(r"\\hwpart\{([^}]+)\}\{([^}]+)\}", r"\\section{Part \1. \2}", mdtex)
            mdtex = mdtex.replace(r"\subpart{", r"\subsection{")
            mdtex = re.sub(r"\\Needspace\{[^}]+\}", "", mdtex)
            rendered = pandoc(macros + "\n" + mdtex)
            # Jupyter should parse the tables as Markdown, without a raw HTML
            # center div swallowing them. Literal pipes in math must not be
            # mistaken for table column separators by Markdown renderers.
            rendered = re.sub(r"</?div[^>]*>\s*", "", rendered)
            rendered = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$",
                              lambda m: re.sub(r"(?<!\\)\|", r"\\vert ", m[0]),
                              rendered, flags=re.S)
            # Display equations need block boundaries; blank paragraphs inside
            # aligned/gathered environments confuse Markdown math readers.
            rendered = re.sub(r"\$\$(.*?)\$\$",
                              lambda m: "\n\n$$\n" + re.sub(r"\n\s*\n", "\n", m[1].strip()) + "\n$$\n\n",
                              rendered, flags=re.S)
            rendered = re.sub(r"\n{3,}", "\n\n", rendered)
            attachments = {}
            for filename in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
                target = Path(temporary) / Path(filename).stem
                subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "180", str(ROOT / filename), str(target)], check=True, capture_output=True)
                name = target.name + ".png"
                attachments[name] = {"image/png": base64.b64encode(target.with_suffix(".png").read_bytes()).decode()}
                rendered = rendered.replace(filename, "attachment:" + name)
            rendered = re.sub(r'<embed src="([^"]+)"[^>]*?/?>', r'![Report figure](\1)', rendered)
            # Pandoc image size attributes are not Jupyter Markdown syntax.
            rendered = re.sub(r"(!\[[^\]]*\]\([^)]*\))\{[^}]*\}", r"\1", rendered)
            # Pandoc turns terminal LaTeX line breaks in captions into one
            # literal backslash. Clean rendered Markdown, preserving math rows.
            rendered = re.sub(r"(?m)(?<!\\)\\$", "", rendered)
            md(rendered, tex, attachments)

    md("""# Appendix C: executable source and notebook outputs

The source below is the complete implementation used for the report. The files are separated into data, exact fields, samplers, metrics, training, experiments and plotting, as requested. Each `%%writefile` cell creates one module; execution of the experiments is controlled by the later driver cells.

## C.1. Restore the embedded records into a fresh workspace

The notebook file must be saved as `HW4_solution.ipynb` in the working directory or its `HW4/` subdirectory. This setup uses a temporary workspace so the original report files are preserved. Keep the kernel alive while inspecting or copying regenerated files.
""", r"\clearpage\section*{Appendix C: executable source and notebook outputs}" + "\n" + pandoc_to_latex("""The following cells contain the complete implementation, including all training, sampling, metrics and plotting code. Run them in order in Jupyter. The output cells distinguish newly computed checks from saved experimental results.

## C.1. Restore the embedded records into a fresh workspace

Save the notebook as `HW4_solution.ipynb` in the current directory or its `HW4/` subdirectory. The setup creates a temporary workspace; source files, CSV/JSON records and figures are restored there. Keep the kernel alive while inspecting or copying regenerated files."""))
    code('''from pathlib import Path
import base64
import hashlib
import json
import os
import sys
import tempfile

candidates = [Path("HW4_solution.ipynb"), Path("HW4/HW4_solution.ipynb")]
previous_notebook = globals().get("notebook_path")
if previous_notebook is not None:
    candidates.insert(0, Path(previous_notebook))
notebook_path = next((p.resolve() for p in candidates if p.is_file()), None)
if notebook_path is None:
    raise FileNotFoundError("Save HW4_solution.ipynb in this directory first.")
notebook_record = json.loads(notebook_path.read_text())
workspace_handle = tempfile.TemporaryDirectory(prefix="hw4_notebook_")
WORK = Path(workspace_handle.name)
(WORK / "hw4").mkdir()
for name, record in notebook_record["metadata"]["hw4_bundle"].items():
    target = (WORK / name).resolve()
    if not target.is_relative_to(WORK):
        raise ValueError(f"Invalid bundled path: {name}")
    payload = base64.b64decode(record["base64"])
    assert hashlib.sha256(payload).hexdigest() == record["sha256"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
os.chdir(WORK)
sys.path.insert(0, str(WORK))
# Re-running this notebook uses its newly restored modules.
for name in list(sys.modules):
    if name == "hw4" or name.startswith("hw4."):
        del sys.modules[name]
print("Embedded records verified; fresh notebook workspace is ready.")
print("CSV tables:", len(list((WORK / "results").glob("*.csv"))))
''')
    modules = [
        ("hw4/__init__.py", "C.2. Package paths"),
        ("hw4/data.py", "C.3. Target distribution and exact sampling (Part A)"),
        ("hw4/fields.py", "C.4. Schedules and exact conditional fields (Parts A–E)"),
        ("hw4/samplers.py", "C.5. All sampling algorithms (Parts B–E)"),
        ("hw4/metrics.py", "C.6. Exact-CDF evaluation metrics (Part G)"),
        ("hw4/train.py", "C.7. Network, objectives and training (Part G)"),
        ("hw4/figures.py", "C.8. Target visualization (Part A)"),
        ("hw4/partAF.py", "C.9. Analytical and numerical checks (Parts A–F)"),
        ("hw4/partG.py", "C.10. Oracle and learned experiments (Part G)"),
        ("hw4/figures_g.py", "C.11. Experimental figures (Part G)"),
        ("hw4/partI.py", "C.12. Quantile and sorted couplings (Part I)"),
        ("hw4/figures_i.py", "C.13. Research figures (Part I)"),
        ("run_all.py", "C.14. Full reproduction driver"),
    ]
    for filename, heading in modules:
        md("## " + heading + "\n\nSource: `" + filename + "`.")
        code("%%writefile " + filename + "\n" + (ROOT / filename).read_text(), filename)

    md("""## C.15. Execute the analytical checks and Part F table

These cells recompute the displayed values. Every numeric column is compared with the embedded CSV record; the assertions allow only floating-point roundoff. The maximum analytic-versus-reference errors are also shown for Parts A and E.""")
    code('''import numpy as np
import pandas as pd
import scipy
import torch
from hw4 import RESULTS
from hw4.partAF import part_a_checks, part_c_checks, part_e_checks, part_f

print("Current Python:", sys.version.split()[0])
print("Current NumPy / SciPy / pandas / PyTorch:",
      np.__version__, scipy.__version__, pd.__version__, torch.__version__)
recorded = json.loads((RESULTS / "repro.json").read_text())["environment"]
print("Recorded experiment Python:", recorded["python"])

check_functions = {
    "partA_checks": part_a_checks,
    "partC_checks": part_c_checks,
    "partE_checks": part_e_checks,
    "partF": part_f,
}
fresh_checks = {}
for name, function in check_functions.items():
    fresh = function()
    saved = pd.read_csv(RESULTS / f"{name}.csv")
    assert list(fresh.columns) == list(saved.columns)
    assert len(fresh) == len(saved)
    columns = list(fresh.select_dtypes(include="number").columns)
    np.testing.assert_allclose(fresh[columns], saved[columns],
                               rtol=1e-10, atol=1e-12)
    fresh_checks[name] = fresh
    message = f"{name}: {len(fresh)} rows recomputed; saved values agree."
    if "abs_diff" in fresh:
        message += f" Max analytic/reference error = {fresh.abs_diff.max():.3e}."
    print(message)
''')
    code('''print("Freshly computed Part F table:")
print(fresh_checks["partF"].to_string(index=False, float_format="%.10f"))
print("\\nFreshly computed Part C loss-floor checks:")
print(fresh_checks["partC_checks"].to_string(index=False, float_format="%.8f"))
''')
    md("""## C.16. Recorded experimental results: reload and aggregate

The following outputs are recomputed summaries of the saved CSVs, not a new training run. The learned-method standard deviation is calculated across the three model means after averaging the three sampling repetitions within each model, matching Tables G.8–G.9 and B.1.""")
    code('''g2 = pd.read_csv(RESULTS / "G2_samplers.csv")
selected = g2[(g2["field"] == "learned") & (g2["nfe"] == 1000)]
metrics = ["w1", "ks", "mean_err", "var_err", "pos_mass_err", "resp_err"]
per_model = selected.groupby(["sampler", "model_seed"])[metrics].mean()
summary = per_model.groupby("sampler").agg(["mean", "std"])
print("Recorded experiments, NFE=1000: mean +/- between-model sd")
for metric in metrics:
    formatted = summary[metric].apply(
        lambda row: f"{row['mean']:.4f} +/- {row['std']:.4f}", axis=1)
    print("\\n" + metric + "\\n" + formatted.to_string())
assert len(selected) == 7 * 3 * 3
print("\\nVerified: 7 methods x 3 models x 3 sampling repetitions.")
''')
    code('''convergence = pd.read_csv(RESULTS / "I1_convergence_reference.csv")
assert len(convergence) == 132
assert set(convergence["rep"]) == {0, 1, 2}
paired = convergence.pivot(
    index=["field", "coupling", "model_seed", "rep"],
    columns=["method", "nfe"], values="w1")
refinement = (paired[("heun", 1000)] - paired[("heun", 2000)]).abs()
print("Recorded paired convergence control:", len(convergence), "rows")
print("Largest |W1(Heun-1000) - W1(Heun-2000)|:",
      f"{refinement.max():.9g}")
print("\\nMean W1 across recorded models/repetitions:")
print(convergence.groupby(["field", "coupling", "method", "nfe"])
      ["w1"].mean().to_string(float_format="%.6f"))
''')
    md("""## C.17. Optional full rerun

The default `False` value preserves the recorded experiment tables. Set it to `True` to regenerate the experiments, checkpoints and figures from scratch using the source cells above. The source runs in a subprocess so multiprocessing workers can import the package normally. Install the pinned dependencies from the restored `requirements.txt` before a full reproduction run.

The narrative and embedded report figures describe the submitted run; after a new training run, update those reported values and figures before exporting a revised report.""")
    code('''import subprocess

RERUN_FULL = False
if RERUN_FULL:
    subprocess.run([sys.executable, "run_all.py"], cwd=WORK, check=True)
    print("Full pipeline completed; regenerated files are in WORK.")
else:
    print("Full training/sampling pipeline not rerun.")
    print("Analytical checks above are fresh; G/I summaries use saved CSVs.")
''')

    bundle = {}
    paths = sorted((ROOT / "results").glob("*.csv")) + sorted((ROOT / "results").glob("*.json"))
    paths += sorted((ROOT / "figures").glob("*.pdf")) + [ROOT / "requirements.txt"]
    for path in paths:
        payload = path.read_bytes()
        bundle[str(path.relative_to(ROOT))] = {"sha256": hashlib.sha256(payload).hexdigest(),
                                                "base64": base64.b64encode(payload).decode()}
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.9"},
            "hw4_bundle": bundle,
            "hw4_pdf_preamble": preamble,
            "hw4_source_report_sha256": digest(original),
        },
    }
    target = ROOT / "HW4_solution.ipynb"
    if target.exists():
        previous = json.loads(target.read_text())
        old_code = [c for c in previous["cells"] if c["cell_type"] == "code"]
        new_code = [c for c in cells if c["cell_type"] == "code"]
        old_sources = ["".join(c["source"]) for c in old_code]
        new_sources = [c["source"] for c in new_code]
        if old_sources == new_sources and previous["metadata"].get("hw4_bundle") == bundle:
            for old, new in zip(old_code, new_code):
                new["execution_count"] = old["execution_count"]
                new["outputs"] = old["outputs"]
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    print(f"Created {target.name}: {len(cells)} cells; {len(bundle)} bundled files.")


def pandoc_to_latex(markdown):
    return subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"],
                          input=markdown, text=True, capture_output=True, check=True).stdout


if __name__ == "__main__":
    main()
