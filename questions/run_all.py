"""Run all seven question scripts in order: python questions/run_all.py

Each script's printed output is also saved to questions/output/qN_output.txt
(used by the paper's code appendix).
"""
import contextlib, io, pathlib, runpy, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for script in sorted(HERE.glob("q[1-7]_*.py")):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_path(str(script), run_name="__main__")
    text = buf.getvalue()
    print(text, end="")
    kept = [l for l in text.splitlines() if not l.strip().startswith("Figure saved")]
    (HERE / "output" / f"{script.name[:2]}_output.txt").write_text("\n".join(kept).rstrip() + "\n")
