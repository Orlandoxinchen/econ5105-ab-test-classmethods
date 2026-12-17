"""Build Presentation_by_Question.ipynb: one section per question, code cell = the question script."""
import ast, pathlib
import nbformat as nbf

HERE = pathlib.Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells = [nbf.v4.new_markdown_cell(
    "# Did the Ad Work? ECON 5105 Final Project, Option 1\n"
    "**Xinchen Leng** · one question per section. Each code cell is the script "
    "`questions/qN_*.py`; shared helpers (data loading, the z-test, simulations, plot style) "
    "are in `questions/common.py`.\n\n"
    "| | Question | Method (course homework) |\n|---|---|---|\n"
    "| Q1 | Is the experiment well randomized? | Welch t-test (HW5), chi-square |\n"
    "| Q2 | Did the ad raise conversion? | two-proportion z-test (HW5 Q3), simulation under H0 |\n"
    "| Q3 | How large is the lift? | 95% CI, unpooled SE |\n"
    "| Q4 | Was the experiment large enough? | power, MDE, sample size (HW4) |\n"
    "| Q5 | Is the result robust? | OLS with HC1 SEs (HW5 Part 2) |\n"
    "| Q6 | Does the effect differ by day or time? | subgroup z-tests, Bonferroni |\n"
    "| Q7 | Is the effect economically meaningful? | lift per 100,000 users, break-even |"),
    nbf.v4.new_code_cell("import sys\nsys.path.insert(0, 'questions')   # run from the repository root\n%matplotlib inline")]

for script in sorted(HERE.glob("q[1-7]_*.py")):
    src = script.read_text()
    doc = ast.get_docstring(ast.parse(src))
    body = src.split('"""', 2)[2].lstrip("\n")          # code without the docstring
    title, _, rest = doc.partition("\n")
    cells.append(nbf.v4.new_markdown_cell(f"## {title}\n\n{rest.strip()}\n\n*Script:* `questions/{script.name}`"))
    cells.append(nbf.v4.new_code_cell(body.rstrip()))

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE.parent / "Presentation_by_Question.ipynb"
nbf.write(nb, out)
print(out)
