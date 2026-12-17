#!/usr/bin/env bash
# Rebuild every number, table, figure, the notebook, the slides and the paper from data/marketing_AB.csv.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY src/analysis.py               # results/numbers.{tex,json}, results/results.json, results/tables/, figures/fig*.{pdf,png}
$PY questions/run_all.py          # questions/output/: one printed answer + one figure per question
$PY questions/build_presentation_notebook.py
jupyter nbconvert --to notebook --execute --inplace Presentation_by_Question.ipynb
$PY src/build_tables_zh.py        # results/tables_zh/ (Chinese paper)
$PY src/build_diagrams.py         # figures/diag_*.png (schematic diagrams)
$PY src/build_title_art.py        # figures/title_art.png (cover illustration)
$PY src/build_notebook.py         # Final_Project_Option1_AB_Test.ipynb from src/analysis.py
jupyter nbconvert --to notebook --execute --inplace Final_Project_Option1_AB_Test.ipynb
$PY src/build_slides_diagrams.py  # slides/AB_Test_Presentation_Diagrams.pptx

if command -v tectonic >/dev/null; then
  (cd paper && tectonic paper.tex && tectonic paper_zh.tex)
else
  echo "tectonic not found: skipping paper/paper.pdf and paper/paper_zh.pdf"
fi
echo "Done."
