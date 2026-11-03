# HW4 Notebook edition

- `HW4_solution.ipynb`: complete report, embedded figures/results, executable source and saved outputs.
- `HW4_solution.pdf`: report plus visible code/output; the notebook and CSV/JSON files are also embedded as PDF attachments.
- `hw4.pdf`: original assignment handout, not the solution.

Open the notebook in Jupyter or VS Code and run its code cells in order. The default execution recomputes the A/C/E/F checks and summarizes the saved G/I experiments. The notebook restores its own source and records into a fresh temporary workspace; it can run without the surrounding source folder. A full training/sampling reproduction is available by setting `RERUN_FULL = True` in the last code cell. The temporary workspace lasts for the kernel session; copy any regenerated files you want to retain before shutting down the kernel.

To execute and export from this directory, install the scientific dependencies in `requirements.txt`, the additional tools in `notebook-requirements.txt`, and system tools Pandoc, TeX Live/latexmk and Poppler. Then run:

```sh
.venv/bin/python execute_notebook.py
.venv/bin/python export_notebook.py
```

`make_notebook.py` rebuilds the notebook from `HW-Template.tex`, the Python modules, and the recorded results. It overwrites notebook-only edits; run it only when regenerating from those source files. Existing executed outputs are retained only when the entire code-cell sequence and bundled records are unchanged.

For report cells, the generator removes terminal LaTeX line breaks from the rendered Markdown captions while retaining the original LaTeX for PDF export. This prevents visible stray backslashes in Jupyter without changing equation row separators.

The PDF exporter preserves the original LaTeX layout for unchanged report cells, and prints every code cell and its saved output. If a report Markdown cell has been edited, its stored hash changes and the exporter converts the edited Markdown instead. After edits, inspect the PDF again, including the one-page Part H requirement.

For PDF-only upload, use `HW4_solution.pdf`. A PDF reader with attachment support can extract `HW4_solution.ipynb` and the original numeric tables. Whether the course accepts embedded source attachments still depends on the instructor/platform; the assignment itself does not mandate ZIP packaging. The PDF visibly contains the complete code even when the platform preview hides attachments.
