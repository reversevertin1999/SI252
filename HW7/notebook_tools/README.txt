HW7 notebook submission — Stochastic Bandits: One Problem, Four Algorithms

Deliverables
  build/HW-Template.pdf       LaTeX report (29 pages): derivations for Parts A–E, numerical
                              checkpoint F, experiments G and research extension H (Option H4),
                              with every table generated from the saved results.
  build/HW7_Submission.pdf    Executed Jupyter notebook exported to PDF (36 pages): the full report
                              text with the code placed right after the question it answers, all
                              outputs, 8 figures, the raw summary tables and the references. Embeds
                              HW7_Submission.ipynb, .py and requirements.txt as extractable
                              attachments: extracting the .ipynb and running it top to bottom
                              (Restart Kernel and Run All, ~15 s) reproduces every number and
                              writes the CSV/JSON tables to HW7_notebook_output/results/.
  HW7_Submission.ipynb        Editable, fully executed notebook (34 code cells, sequential
                              execution counts, no errors, no warnings). Run "Restart Kernel and
                              Run All"; it recreates every number, table and figure in ~15 s.
  HW7_Submission.py / .html   Plain-Python and HTML exports of the same notebook.

Reproduction
  Master seed 2522026.  All reward streams U[r,a,n] and all action-randomisation streams are
  derived from it through named SeedSequence spawn keys, so reruns are bit-identical on the
  same NumPy version.  Dependencies: numpy, scipy, matplotlib, jupyter, nbconvert (versions
  printed by the first notebook cell).  Hardware: AMD EPYC 9684X; core study 10^7 rounds in
  ~2.5 s wall time (vectorised across repetitions).

  From this directory:
    make                                   # LaTeX report -> build/HW-Template.pdf
    python code/g_study.py                 # core study (2 instances x 5 configs x M=200 x T=5000)
    python code/g_gb.py                    # GB ablations (G(c)) and reward-shift check (G(d))
    python code/h4_entropy.py              # Part H (Option H4): entropy-regularised GB
    python code/plot_figs.py               # figures -> fig/
    python code/make_tables.py             # LaTeX table macros -> results/tables_macros.tex
    python notebook_tools/build_notebook.py     # rebuild the notebook from the .tex and the code
    python notebook_tools/execute_notebook.py   # execute all cells in a fresh kernel
    python notebook_tools/export_notebook.py    # export PDF/HTML/.py with attachments

Layout
  code/hw7_lib.py        learners (eps-greedy, UCB1, TS, GB), simulator, seeded streams, statistics
  code/g_study.py        Part G core experiment
  code/g_gb.py           Part G(c) ablations and G(d) reward-shift check
  code/h4_entropy.py     Part H experiment
  code/plot_figs.py      all figures
  code/make_tables.py    all LaTeX table bodies (single source of truth for the report)
  results/               JSON summaries, npz arrays, tables_macros.tex, f_numbers.json
  fig/                   figures used by the LaTeX report
  notebook_tools/        notebook builder / executor / exporter and LaTeX template
  hw7.pdf                original assignment handout
