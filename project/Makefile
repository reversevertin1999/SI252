UV := uv run --no-sync
BUILD := .cache/phase5
LATEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error
export CUDA_VISIBLE_DEVICES :=
export PYTHONDONTWRITEBYTECODE := 1
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv

.PHONY: pdf report slides verify reproduce submission

pdf: report slides

report:
	@mkdir -p $(BUILD)/report
	$(UV) latexmk -pdf $(LATEXFLAGS) -outdir=$(BUILD)/report -jobname=SI252_Project_Report report/main.tex
	cp $(BUILD)/report/SI252_Project_Report.pdf report/SI252_Project_Report.pdf.partial
	mv report/SI252_Project_Report.pdf.partial report/SI252_Project_Report.pdf

slides:
	@mkdir -p $(BUILD)/slides
	$(UV) latexmk -xelatex $(LATEXFLAGS) -outdir=$(BUILD)/slides -jobname=SI252_Project_Slides slides/main.tex
	cp $(BUILD)/slides/SI252_Project_Slides.pdf slides/SI252_Project_Slides.pdf.partial
	mv slides/SI252_Project_Slides.pdf.partial slides/SI252_Project_Slides.pdf

verify:
	sha256sum --check --quiet frozen_inputs.sha256

reproduce: verify
	bash scripts/replay.sh

submission: pdf verify
	$(UV) python scripts/package_submission.py
