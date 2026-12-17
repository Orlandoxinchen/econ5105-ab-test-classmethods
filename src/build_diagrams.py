"""Schematic diagrams for the slides (figures/diag_*.png). Same palette as the deck: navy, grey, white.
All numbers come from results/numbers.json and results/results.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = json.loads((ROOT / "results" / "numbers.json").read_text())
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "figures"
NAVY, GREY, LIGHT, INK, RED = "#1F3A5F", "#8A8A8A", "#D9DEE6", "#111111", "#8B1E2D"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"]})

def box(ax, x, y, w, h, text, fc="white", ec=NAVY, color=INK, size=13, bold=False, lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)

def arrow(ax, a, b, color=INK, lw=1.4, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1. Why randomization identifies the effect -------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
box(ax, 0.2, 2.6, 2.6, 1.5, "Random\nassignment", fc=NAVY, color="white", bold=True)
box(ax, 4.6, 2.6, 2.8, 1.5, "Ad  vs.  PSA\n(same ad slots)")
box(ax, 9.2, 2.6, 2.6, 1.5, "Purchase\n(converted)")
arrow(ax, (2.85, 3.35), (4.55, 3.35)); arrow(ax, (7.45, 3.35), (9.15, 3.35))
ax.text(8.3, 3.65, "effect Δ", ha="center", fontsize=12, color=NAVY, fontweight="bold")
box(ax, 3.9, 5.4, 4.2, 1.3, "Targeting, user interest\n(confounders)", ec=GREY, color=GREY, size=12)
arrow(ax, (6.0, 5.35), (6.0, 4.2), color=GREY, ls=(0, (3, 2)))
arrow(ax, (8.15, 6.0), (10.4, 4.2), color=GREY, rad=-0.25)
ax.plot([5.7, 6.3], [4.55, 5.05], color=RED, lw=2.2); ax.plot([5.7, 6.3], [5.05, 4.55], color=RED, lw=2.2)
ax.text(6.0, 1.9, "Randomization cuts the link from confounders to treatment,\nso the difference in purchase rates is causal.",
        ha="center", va="top", fontsize=11.5, color=INK)
save(fig, "diag_design")

# 2. Sample split ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.8, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 12); ax.axis("off")
sa, sp = float(N["ShareAd"]), float(N["SharePsa"])
ax.add_patch(Rectangle((0, 5.0), sa, 2.8, fc=NAVY, ec="white", lw=1))
ax.add_patch(Rectangle((sa, 5.0), sp, 2.8, fc="white", ec=NAVY, lw=1.2, hatch="///"))
ax.text(sa / 2, 6.4, f"Ad arm · {N['ShareAd']}%", ha="center", va="center", color="white", fontsize=15, fontweight="bold")
ax.annotate(f"PSA arm · {N['SharePsa']}%", xy=(sa + sp / 2, 7.8), xytext=(80, 10.3),
            ha="center", fontsize=14, color=INK, arrowprops=dict(arrowstyle="-", lw=0.9, color=INK))
ax.text(0, 3.6, f"Ad: {N['NAd']} users, {N['XAd']} purchases", ha="left", fontsize=13, color=INK)
ax.text(0, 2.1, f"PSA: {N['NPsa']} users, {N['XPsa']} purchases", ha="left", fontsize=13, color=INK)
ax.text(0, 0.4, f"Total: {N['N']} users", ha="left", fontsize=12, color=GREY)
save(fig, "diag_split")

# 3. Method pipeline ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.0, 2.0)); ax.set_xlim(0, 30.5); ax.set_ylim(0, 4.6); ax.axis("off")
steps = [("Data\n588k users", False), ("z-test +\n95% CI", True), ("Simulation\nunder H$_0$", False),
         ("Power\n& MDE", False), ("OLS with\ndummies", False), ("Subgroups\nBonferroni", False)]
bw, gap = 3.9, 1.3
for i, (t, main) in enumerate(steps):
    x = 0.2 + i * (bw + gap)
    box(ax, x, 1.2, bw, 2.2, t.replace("588k", N["N"]), fc=NAVY if main else "white", color="white" if main else INK,
        size=14, bold=main)
    if i:
        arrow(ax, (x - gap + 0.1, 2.3), (x - 0.1, 2.3))
ax.text(0.2 + (bw + gap) + bw / 2, 0.55, "primary", ha="center", fontsize=12, color=NAVY)
ax.text(0.2 + 3.5 * (bw + gap) + bw / 2, 0.55, "checks and robustness", ha="center", fontsize=12, color=GREY)
save(fig, "diag_pipeline")

# 4. Coefficient plot of all estimates --------------------------------------------------------
L = list(R["lpm"].values())
rows = [("Difference in proportions", R["diff"], R["ci_lo"], R["ci_hi"], True),
        ("OLS, no controls", L[0]["b"], L[0]["lo"], L[0]["hi"], False),
        ("OLS + day dummies", L[1]["b"], L[1]["lo"], L[1]["hi"], False),
        ("OLS + day + hour", L[2]["b"], L[2]["lo"], L[2]["hi"], False),
        ("Drop top 1% exposure", R["trim_b"], R["trim_lo"], R["trim_hi"], False),
        ("OLS + log(total ads)*", L[3]["b"], L[3]["lo"], L[3]["hi"], False)]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for k, (lab, b, lo, hi, main) in enumerate(rows):
    y = len(rows) - 1 - k
    col = GREY if lab.endswith("*") else NAVY
    ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=2.2)
    ax.plot(b * 100, y, "s" if main else "o", color=col if main else "white", mec=col, ms=8, mew=1.6)
ax.axvline(R["diff"] * 100, color=NAVY, lw=0.8, ls=":")
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=11)
ax.set_xlim(-0.05, 1.1); ax.set_xlabel("Lift, Ad − PSA (percentage points), 95% CI", fontsize=11)
for sp_ in ("top", "right", "left"): ax.spines[sp_].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.text(1.1, 5.45, "* post-treatment control", ha="right", fontsize=9.5, color=GREY)
save(fig, "diag_estimates")

# 5. Icon array: who among ad-arm buyers was caused by the ad --------------------------------
share = round(float(N["AttribShare"]))
fig, ax = plt.subplots(figsize=(5.0, 3.9)); ax.set_xlim(-0.6, 9.6); ax.set_ylim(-3.4, 9.8); ax.axis("off"); ax.set_aspect("equal")
for i in range(100):
    r, c = divmod(i, 10)
    caused = i < share
    ax.add_patch(Circle((c, 9 - r), 0.36, fc=NAVY if caused else "white", ec=NAVY if caused else GREY, lw=1.2))
ax.add_patch(Circle((0.0, -1.0), 0.3, fc=NAVY, ec=NAVY)); ax.text(0.5, -1.0, f"{share} caused by the ad", va="center", fontsize=12)
ax.add_patch(Circle((0.0, -2.0), 0.3, fc="white", ec=GREY)); ax.text(0.5, -2.0, f"{100-share} would buy anyway", va="center", fontsize=12)
ax.text(4.5, -3.0, "Every 100 purchases in the ad arm", ha="center", va="center", fontsize=11, color=GREY)
save(fig, "diag_icons")
print("ok")

# 6. What the estimate is relative to (limitations) -----------------------------------------
fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(-1.6, 8.6); ax.axis("off")
base = 0.0; sc = 2.4
pa, pp_ = float(N["PAd"]), float(N["PPsa"])
ax.add_patch(Rectangle((0.6, base), 2.2, 3.6, fc="white", ec=GREY, lw=1.4, ls=(0, (4, 3))))
ax.text(1.7, 1.8, "?", ha="center", va="center", fontsize=30, color=GREY)
ax.add_patch(Rectangle((3.9, base), 2.2, pp_ * sc, fc="white", ec=NAVY, lw=1.4, hatch="///"))
ax.add_patch(Rectangle((7.2, base), 2.2, pa * sc, fc=NAVY, ec=NAVY, lw=1.4))
for x, lab in [(1.7, "No ad\n(not observed)"), (5.0, "PSA"), (8.3, "Ad")]:
    ax.text(x, -0.35, lab, ha="center", va="top", fontsize=12, color=INK)
ax.text(5.0, pp_ * sc + 0.25, f"{N['PPsaShort']}%", ha="center", fontsize=12)
ax.text(8.3, pa * sc + 0.25, f"{N['PAdShort']}%", ha="center", fontsize=12)
ax.plot([0.3, 9.7], [base, base], color=INK, lw=1)
ax.annotate("", xy=(8.3, pa * sc + 1.0), xytext=(5.0, pa * sc + 1.0), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.4))
ax.text(6.65, pa * sc + 1.25, "estimated Δ", ha="center", fontsize=12, color=NAVY, fontweight="bold")
save(fig, "diag_baseline")

# 7. Take-away chain (conclusion) -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.8, 5.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 13.4); ax.axis("off")
chain = [("Randomized\nad vs. PSA", False), (f"+{N['DiffShort']} pp conversion\n(+{N['Lift']}%)", True),
         (f"{N['IncrPerHundredK']} extra purchases\nper 100,000 users", False),
         (f"Pays if profit per sale\n> {N['BreakEven']} × cost per user", False)]
for k, (t, main) in enumerate(chain):
    y = 10.6 - k * 3.4
    box(ax, 0.6, y, 8.8, 2.3, t, fc=NAVY if main else "white", color="white" if main else INK, size=13, bold=main)
    if k:
        arrow(ax, (5.0, y + 3.35), (5.0, y + 2.35))
save(fig, "diag_takeaway")
print("ok2")
