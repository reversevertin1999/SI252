"""Compare an isolated CPU run with the scientific results and figures in the release."""
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

from PIL import Image


TABLES = {
    "results": "dp_check.json pilot.json pilot_lambda0.json recheck/paired_summary.json",
    "results/mmlu1000": "summary.json deadline_budget.csv deadline_lambda.csv fqi_vs_large.csv fqi_test_decisions.csv test_error_correlation.csv",
    "results/gsm20": "timing.csv timing.md estimate.json",
    "results/gsm500": "timing.csv main_deadline_budget.csv main_deadline_lambda.csv fold_deadline_budget.csv oof_deadline_budget.csv fqi_decisions.csv single_calibration.csv unlimited_predictions.csv pairwise_errors.csv model_errors.csv summary.json report.md",
    "results/phase3_mmlu": "decision.json frozen_selection.json validation_candidates.csv fixed_k_test.csv test_predictions.csv report.md",
    "results/phase4": "theory.json deadline_folds.csv deadline_parameters.csv deadline_qid.csv deadline_summary.csv deadline_report.md threshold_coefficients.csv threshold_grid.csv threshold_metrics.csv threshold_oof.csv threshold_report.md threshold_summary.json",
    "figures": "fig4_ci_appendix.md",
}
FIGURES = ("fig1_phase_diagram", "fig2_policy_map", "fig3_complementarity", "fig4_deadline_curves")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_pilot(reference, observed, location=""):
    """The extended evaluator adds a greedy baseline. Compare all original experimental fields."""
    if isinstance(reference, dict):
        for key, value in reference.items():
            if key != "protocol" or location:
                check_pilot(value, observed[key], f"{location}/{key}")
    elif isinstance(reference, list):
        for i, (left, right) in enumerate(zip(reference, observed, strict=True)):
            check_pilot(left, right, f"{location}/{i}")
    elif reference != observed:
        raise ValueError(f"Historical metric or decision differs at {location}: {reference!r} vs {observed!r}")


def compare(reference, observed):
    expected = digest(reference)
    actual = digest(observed)
    result = {"sha256":actual, "reference_sha256":expected, "comparison":"exact file"}
    if reference.name in ("pilot.json", "pilot_lambda0.json"):
        check_pilot(json.loads(reference.read_text()), json.loads(observed.read_text()))
        result["comparison"] = "original metrics and decisions (current evaluator adds a baseline and protocol text)"
    elif reference.suffix == ".pdf":
        def raster_hash(path):
            info = subprocess.check_output(["pdfinfo", path], text=True)
            if not any(line.split() == ["Pages:", "1"] for line in info.splitlines()):
                raise ValueError("Expected one PDF page")
            pixels = subprocess.check_output(["pdftoppm", "-r", "100", "-singlefile", "-png", path])
            return sha256(pixels).hexdigest()
        if raster_hash(reference) != raster_hash(observed):
            raise ValueError("PDF rendering differs from reference at 100 dpi")
        result["comparison"] = "one page and identical 100-dpi reference rendering"
    elif reference.suffix == ".png":
        with Image.open(reference) as ref, Image.open(observed) as img:
            if ref.size != img.size or ref.info.get("dpi") != img.info.get("dpi") or ref.convert("RGBA").tobytes() != img.convert("RGBA").tobytes():
                raise ValueError("PNG dimensions, DPI or pixels differ from reference")
        result["comparison"] = "identical dimensions, DPI and RGBA pixels"
    elif expected != actual:
        raise ValueError("Frozen output differs. The exact-file release check retains floating-point precision.")
    if reference.suffix == ".csv":
        with observed.open(newline="") as stream:
            result["data_rows"] = sum(1 for _ in csv.DictReader(stream))
    return result


def verify(project, work):
    paths = [Path(folder)/name for folder, names in TABLES.items() for name in names.split()]
    graphs = [Path("results/mmlu1000/benchmark_overview")]
    graphs.extend(Path(folder)/name for folder in ("figures", "figures/single_column") for name in FIGURES)
    paths.extend(graph.with_suffix(ext) for graph in graphs for ext in (".pdf", ".png"))
    inputs = [p.relative_to(work) for folder in ("data", "traces") for p in (work/folder).rglob("*") if p.is_file()]
    inputs.extend(p.relative_to(work) for pattern in ("*.stats.json", "*.cgroup_peak_bytes")
                  for p in (work/"results").rglob(pattern))
    checks, errors = {}, {}
    for p in inputs:
        if digest(project/p) != digest(work/p):
            errors[str(p)] = "Copied input differs from frozen input"
    for p in paths:
        try:
            checks[str(p)] = compare(project/p, work/p)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            errors[str(p)] = str(error)
    output = {"passed":not errors, "inputs_checked":len(inputs), "outputs_expected":len(paths),
              "outputs_matched":len(checks), "checked":checks, "errors":errors}
    (work/"verification.json").write_text(json.dumps(output, indent=2, ensure_ascii=False)+"\n")
    if errors:
        details = "\n".join(f"  {key}: {message}" for key, message in errors.items())
        raise SystemExit(f"Reproduction differs from the release. See {work/'verification.json'}\n{details}")
    print(f"Verified {len(inputs)} inputs and {len(checks)} reconstructed outputs.", flush=True)
