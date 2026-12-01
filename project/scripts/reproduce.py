"""Recompute the course-project experiments from archived outputs in an isolated directory."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic


PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("qwen", "llama", "gemma", "phi", "mistral", "large")


def stage_inputs(work):
    shutil.copytree(PROJECT / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
    # Physical copies protect archived files even when an evaluation script opens a path for writing.
    for name in ("data", "traces"):
        shutil.copytree(PROJECT / name, work / name)
    for dataset in ("gsm20", "gsm500"):
        dest = work / "results" / dataset
        dest.mkdir(parents=True)
        for alias in MODELS:
            for suffix in ("stats.json", "cgroup_peak_bytes"):
                filename = f"{alias}.{suffix}"
                shutil.copyfile(PROJECT / "results" / dataset / filename, dest / filename)
    (work / "results/recheck").mkdir()


def prepare_font_cache(directory):
    """Use the system's full Lato faces consistently when a same-family web subset is also installed."""
    os.environ["MPLCONFIGDIR"] = str(directory)
    from matplotlib import font_manager
    preferred = set()
    for style in ("Regular", "Semibold", "Bold"):
        families, filename = subprocess.check_output(
            ["fc-match", "-f", "%{family}\n%{file}", f"Lato:style={style}"], text=True).splitlines()
        if "Lato" not in families.split(","):
            raise SystemExit("Rendering the release figures requires the Lato system fonts (fonts-lato on Debian).")
        preferred.add(Path(filename).resolve())
    manager = font_manager.fontManager
    manager.ttflist.sort(key=lambda f: f.name == "Lato" and Path(f.fname).resolve() not in preferred)
    font_manager.json_dump(manager, directory/f"fontlist-v{font_manager.FontManager.__version__}.json")


def commands():
    yield "solver_dp.py",
    yield "compare_prefill.py",
    for penalty, output in (("0.01", "pilot"), ("0", "pilot_lambda0")):
        yield ("evaluate.py", "--data", "data/pilot.jsonl", "--traces", "traces/qwen.jsonl", "traces/phi.jsonl",
               "--comm-ms", "5", "--lambda-per-kib", penalty, "--out", f"results/{output}.json")
    yield ("report_mmlu.py", "--data", "data/mmlu1000.jsonl", "--traces",
           *(f"traces/mmlu1000/{m}.jsonl" for m in MODELS[:-1]), "--large-trace", "traces/mmlu1000/large.jsonl",
           "--out-dir", "results/mmlu1000")
    yield "plot_mmlu.py", "results/mmlu1000"
    yield "summarize_gsm.py",
    yield ("summarize_gsm.py", "--formal", "--data", "data/gsm500.jsonl", "--traces", "traces/gsm500",
           "--results", "results/gsm500")
    yield "evaluate_gsm.py",
    yield "diagnose_pooling.py",
    yield "diagnose_deadlines.py",
    yield "threshold_consistency.py",
    yield "theory_phase4.py",
    yield "plot_figures.py",


def main():
    if Path(sys.prefix).resolve() != (PROJECT / ".venv").resolve():
        sys.exit("Run from the project environment: uv run --no-sync python scripts/reproduce.py")
    cache = PROJECT / ".cache/phase5"
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="reproduction-", dir=cache))
    print(f"Isolated reproduction: {work}", flush=True)
    stage_inputs(work)
    font_dir = work / ".cache/matplotlib"
    prepare_font_cache(font_dir)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES":"", "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
           "PYTHONDONTWRITEBYTECODE":"1", "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
           "MPLCONFIGDIR":str(font_dir), "SOURCE_DATE_EPOCH":"0"}
    start = monotonic()
    for script, *args in commands():
        print(f"[{monotonic()-start:.0f}s] {script} {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", str(work / "src" / script), *args], check=True, cwd=work, env=env)
    from reproduce_verify import verify
    verify(PROJECT, work)
    print(f"Completed in {monotonic()-start:.1f} seconds. Verification: {work/'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
