"""Turn analysis.py (# %% cells) into the companion notebook ../Final_Project_Option1_AB_Test.ipynb."""
import pathlib, re, nbformat

src = pathlib.Path(__file__).with_name("analysis.py").read_text()
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = block.partition("\n")
    if "[markdown]" in head:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = pathlib.Path(__file__).resolve().parent.parent / "Final_Project_Option1_AB_Test.ipynb"
nbformat.write(nb, out)
print(out)
