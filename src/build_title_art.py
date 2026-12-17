"""Line-art illustration of the experiment for the title slide: figures/title_art.png.
Users -> random assignment -> ad screen / PSA screen -> conversion bars (real rates from numbers.json)."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = json.loads((ROOT / "results" / "numbers.json").read_text())
NAVY, GREY, LIGHT, INK = "#1F3A5F", "#8A8A8A", "#D9DEE6", "#111111"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"]})

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.set_xlim(0, 16); ax.set_ylim(0, 11.5); ax.axis("off"); ax.set_aspect("equal")

def person(x, y, s=1.0, color=GREY, fill="white"):
    ax.add_patch(Circle((x, y + 0.55 * s), 0.28 * s, ec=color, fc=fill, lw=1.3))
    ax.add_patch(FancyBboxPatch((x - 0.38 * s, y - 0.45 * s), 0.76 * s, 0.75 * s,
                                boxstyle="round,pad=0,rounding_size=0.3", ec=color, fc=fill, lw=1.3))

# crowd of users
pos = [(1.0, 7.4), (2.1, 7.4), (3.2, 7.4), (1.55, 5.9), (2.65, 5.9), (1.0, 4.4), (2.1, 4.4), (3.2, 4.4)]
for i, (x, y) in enumerate(pos):
    person(x, y, color=NAVY if i % 3 else GREY)
ax.text(2.1, 2.9, f"{N['N']} users", ha="center", fontsize=13, color=INK)

# randomization node
ax.add_patch(Circle((5.6, 6.0), 0.55, ec=NAVY, fc="white", lw=1.6))
ax.text(5.6, 6.0, "R", ha="center", va="center", fontsize=15, color=NAVY, fontweight="bold")
ax.text(5.25, 5.2, "random\nassignment", ha="center", va="top", fontsize=10, color=GREY)
ax.add_patch(FancyArrowPatch((3.9, 6.0), (5.0, 6.0), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=INK))

def screen(x, y, label, sub, filled, sub_above=False):
    ax.add_patch(FancyBboxPatch((x, y), 3.0, 2.1, boxstyle="round,pad=0,rounding_size=0.18",
                                ec=NAVY, fc="white", lw=1.6))
    ax.add_patch(Rectangle((x + 0.25, y + 0.3), 2.5, 1.5, ec="none", fc=NAVY if filled else LIGHT))
    ax.text(x + 1.5, y + 1.05, label, ha="center", va="center", fontsize=17, fontweight="bold",
            color="white" if filled else NAVY)
    ax.add_patch(Polygon([[x + 1.1, y], [x + 1.9, y], [x + 2.1, y - 0.35], [x + 0.9, y - 0.35]],
                         closed=True, ec=NAVY, fc="white", lw=1.4))
    if sub_above:
        ax.text(x + 1.5, y + 2.35, sub, ha="center", va="bottom", fontsize=11, color=GREY)
    else:
        ax.text(x + 1.5, y - 0.75, sub, ha="center", va="top", fontsize=11, color=GREY)

screen(7.2, 8.0, "AD", f"advertisement · {N['ShareAd']}%", True, sub_above=True)
screen(7.2, 2.6, "PSA", f"public service ann. · {N['SharePsa']}%", False)
for yy in (9.05, 3.65):
    ax.add_patch(FancyArrowPatch((6.05, 6.0 + (0.3 if yy > 6 else -0.3)), (7.1, yy), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.4, color=INK, connectionstyle="arc3,rad=0"))

# conversion bars
base = 1.2; scale = 1.8
for xb, p, txt, lab, filled in [(12.2, float(N["PPsa"]), N["PPsaShort"], "PSA", False), (13.9, float(N["PAd"]), N["PAdShort"], "Ad", True)]:
    h = p * scale
    ax.add_patch(Rectangle((xb, base), 1.1, h, ec=NAVY, fc=NAVY if filled else "white", lw=1.4,
                           hatch=None if filled else "///"))
    ax.text(xb + 0.55, base + h + 0.25, f"{txt}%", ha="center", fontsize=12, color=INK)
    ax.text(xb + 0.55, base - 0.5, lab, ha="center", fontsize=12, color=INK)
ax.plot([11.9, 15.4], [base, base], color=INK, lw=1.0)
ax.text(13.65, 9.9, "conversion rate", ha="center", fontsize=13, color=INK)
ax.text(13.65, 9.2, f"+{N['DiffShort']} pp  (+{N['Lift']}%)", ha="center", fontsize=13, color=NAVY, fontweight="bold")
for yy in (9.05, 3.65):
    ax.add_patch(FancyArrowPatch((10.35, yy), (11.9, 6.0 if yy > 6 else 3.6), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.2, color=GREY, linestyle=(0, (3, 2))))

fig.savefig(ROOT / "figures" / "title_art.png", dpi=300, bbox_inches="tight", transparent=False, facecolor="white")
print("ok")
