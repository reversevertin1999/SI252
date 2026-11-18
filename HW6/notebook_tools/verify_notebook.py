"""Check execution, reproduced results, question coverage, and PDF attachments."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import math
import re
import nbformat
from pypdf import PdfReader

parser = argparse.ArgumentParser()
parser.add_argument("--preserved-files-snapshot", type=Path)
parser.add_argument("--code-snapshot", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
nb = nbformat.read(root / "HW6_Submission.ipynb", as_version=4)
cells = [c for c in nb.cells if c.cell_type == "code"]
assert [c.execution_count for c in cells] == list(range(1, len(cells)+1))
assert not any(o.output_type == "error" for c in cells for o in c.outputs)
for cell in cells:
    for output in cell.outputs:
        output_text = output.get("text", "") + output.get("data", {}).get("text/plain", "")
        assert not re.search(r"RuntimeWarning|All-NaN", output_text), output_text
if args.code_snapshot:
    current_sources = {str(i): hashlib.sha256(c.source.encode()).hexdigest()
                       for i, c in enumerate(nb.cells) if c.cell_type == "code"}
    assert current_sources == json.loads(args.code_snapshot.read_text())
    print("All notebook code sources match the pre-execution snapshot.")
for cell in cells:
    ast.parse(cell.source)
    assert "from hw6_lib" not in cell.source
    assert not cell.metadata.get("jupyter", {}).get("source_hidden", False)
questions = [c.metadata["hw6_question"] for c in nb.cells if "hw6_question" in c.metadata]
expected = [f"{part}{i}" for part, count in zip("ABCDEFG", [3, 6, 4, 5, 4, 3, 2])
            for i in range(1, count+1)]
assert questions == expected


def compare(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for key in a:
            if key not in ("time", "time_s"):
                compare(a[key], b[key], path + "/" + key)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "/" + str(i))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) or (
            math.isnan(a) and math.isnan(b)), (path, a, b)
    else:
        assert a == b, (path, a, b)


for file in sorted((root / "results").glob("*.json")):
    compare(json.loads(file.read_text()),
            json.loads((root / "HW6_notebook_output/results" / file.name).read_text()), file.name)
    print("Results match (excluding runtime):", file.name)
reader = PdfReader(root / "build/HW6_Submission.pdf")
assert reader.attachments["HW6_Submission.ipynb"][0] == (root / "HW6_Submission.ipynb").read_bytes()
assert reader.attachments["HW6_Submission.py"][0] == (root / "HW6_Submission.py").read_bytes()
ast.parse(reader.attachments["HW6_Submission.py"][0].decode())
pages = [p.extract_text() for p in reader.pages]
whole = "\n".join(pages)
assert not re.search(r"RuntimeWarning|All-NaN", whole)
print("No RuntimeWarning or All-NaN diagnostic in notebook outputs or PDF.")
for question in expected:
    assert re.search(r"\b" + question + r"\s", whole), question
assert "Final numerical checks" in whole
assert "All 25 EM curves are monotone" in whole
assert "KF/VI and evidence-ELBO-KL checks passed." in whole
g2_page = next(i+1 for i, t in enumerate(pages) if "G2 Research note:" in t)
g2_end = next(i+1 for i, t in enumerate(pages) if "End of research note." in t)
assert 2 <= g2_end - g2_page <= 3, (g2_page, g2_end)
print("Research note:", g2_page, "through", g2_end-1, "(implementation follows)")
print("Questions:", len(questions), "executed code cells:", len(cells),
      "inline plot outputs:", sum("image/png" in o.get("data", {}) for c in cells for o in c.outputs))
print("PDF pages:", len(pages), "attachments:", list(reader.attachments))
if args.preserved_files_snapshot:
    for name, digest in json.loads(args.preserved_files_snapshot.read_text()).items():
        path = root.parent / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    print("Original report/code/results/figures/archive match the pre-execution snapshot.")
print("All checks passed.")
