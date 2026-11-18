HW6 notebook submission

Final submission: ../build/HW6_Submission.pdf
Editable, executed notebook: ../HW6_Submission.ipynb
Plain Python export: ../HW6_Submission.py
Browser preview: ../HW6_Submission.html

The PDF prints the complete solutions, code, actual outputs, and figures.
The PDF also embeds HW6_Submission.ipynb, HW6_Submission.py, and requirements.txt
as extractable file attachments. No ZIP submission is needed.

To reproduce the calculations, open the notebook and use Restart Kernel and Run All.
It creates HW6_notebook_output in its working directory and requires no original
HW6 code/result/figure files. Alternatively run the exported Python script.
Dependencies: numpy, scipy, matplotlib, sympy, jupyter, nbconvert.

To rerun the current notebook and refresh the submission, run these commands
from the SI252 course directory:
  python HW6/notebook_tools/execute_notebook.py
  python HW6/notebook_tools/export_notebook.py
  python HW6/notebook_tools/verify_notebook.py

For regeneration from the reviewed TeX and Python source, build_notebook.py
re-creates the notebook, replacing notebook edits and outputs. It is not needed
when rerunning an already patched notebook.
The export script requires pandoc, latexmk, XeLaTeX, and Python package pypdf.
It refreshes the research-note figure from the actual notebook run, retains all
inputs/outputs, and verifies that the embedded source equals the delivered files.

The original HW-Template.tex, build/HW-Template.pdf, code/, results/, fig/,
and hw6_submission.tar.gz are preserved.
