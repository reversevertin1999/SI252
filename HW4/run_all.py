"""Recreate every number, table and figure used in the Homework 4 report.

Usage (from this directory):

    python -m venv .venv && .venv/bin/pip install -r requirements.txt   # or: uv venv; uv pip install ...
    .venv/bin/python run_all.py          # about 40-45 minutes on a multi-core CPU, no GPU needed
    make                                 # compiles HW-Template.tex -> build/HW-Template.pdf

Execution order (each step can also be run alone with `python -m hw4.<module>`):
    1. hw4.partAF     analytic checks (Parts A, C, E), Part F table, Figure A.1
    2. hw4.partG      gamma pilot, oracle validation, training of the four models x 3 seeds,
                      learned-vs-oracle samplers, field errors, ablations (Part G)
    3. hw4.figures_g  Part G figures
    4. hw4.partI      research extension I.1 (trains 6 extra flow-matching models)
    5. hw4.figures_i  Part I figures
Machine-readable tables are written to results/, figures to figures/, checkpoints to results/models/.
"""
from hw4 import figures_g, figures_i, partAF, partG, partI

if __name__ == "__main__":
    partAF.main()
    partG.main()
    figures_g.main()
    partI.main()
    figures_i.main()
