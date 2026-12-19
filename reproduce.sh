#!/usr/bin/env bash
# Recompute every number, table and figure from data/marketing_AB.csv.
# Nothing generated is stored in the repository: all output is written by this script.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY src/analysis.py               # results/numbers.{tex,json}, results/results.json, results/tables/, figures/
$PY questions/run_all.py          # questions/output/: printed output + one figure per question
$PY src/build_tables_zh.py        # results/tables_zh/
$PY demo.py                       # demo/demo_result.png

# Notebooks are stored without output; executed copies go to output/
$PY src/build_notebook.py
$PY questions/build_presentation_notebook.py
mkdir -p output
for nb in Final_Project_Option1_AB_Test.ipynb Presentation_by_Question.ipynb; do
  $PY -m jupyter nbconvert --to notebook --execute "$nb" --output-dir output
done
echo "Done. Results are in results/, figures/, questions/output/ and output/."
