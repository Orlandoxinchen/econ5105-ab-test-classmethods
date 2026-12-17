"""Quick demo: the paper's headline test in about 40 lines, step by step.

    python demo.py                 # uses data/marketing_AB.csv
    python demo.py --sims 2000     # fewer simulation draws (faster)

Prints the hand-calculation of the two-proportion z-test (HW5 Q3 style),
the 95% CI, a simulation check under H0 (np.random.seed(42)), and saves
demo/demo_result.png. The full replication of every number, table and
figure in the paper is src/analysis.py.
"""
import argparse, pathlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=ROOT / "data" / "marketing_AB.csv")
ap.add_argument("--sims", type=int, default=10_000)
args = ap.parse_args()

# 1. Data: one row per user; test group "ad" or "psa"; converted True/False
df = pd.read_csv(args.data)
ad, psa = df[df["test group"] == "ad"], df[df["test group"] == "psa"]
n1, x1 = len(ad), int(ad["converted"].sum())
n0, x0 = len(psa), int(psa["converted"].sum())
p1, p0 = x1 / n1, x0 / n0

# 2. Two-proportion z-test with the pooled proportion (H0: p_ad = p_psa)
p_bar = (x1 + x0) / (n1 + n0)
se0 = np.sqrt(p_bar * (1 - p_bar) * (1 / n1 + 1 / n0))
z = (p1 - p0) / se0
p_val = 2 * (1 - stats.norm.cdf(abs(z)))

# 3. 95% CI with the unpooled standard error
se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
lo, hi = (p1 - p0) - 1.96 * se, (p1 - p0) + 1.96 * se

# 4. Simulation under H0: both groups convert at p_bar, same group sizes
np.random.seed(42)
sim_p1 = np.random.binomial(n1, p_bar, args.sims) / n1
sim_p0 = np.random.binomial(n0, p_bar, args.sims) / n0
sim_bar = (sim_p1 * n1 + sim_p0 * n0) / (n1 + n0)
sim_z = (sim_p1 - sim_p0) / np.sqrt(sim_bar * (1 - sim_bar) * (1 / n1 + 1 / n0))

print(f"Users            ad {n1:>9,}   psa {n0:>7,}")
print(f"Conversions      ad {x1:>9,}   psa {x0:>7,}")
print(f"Conversion rate  ad {p1:9.3%}   psa {p0:7.3%}")
print(f"Pooled p-bar     {p_bar:.5f}")
print(f"Pooled SE        {se0:.6f}")
print(f"z                {z:.2f}   (two-sided p = {p_val:.1e})")
print(f"Difference       {100*(p1-p0):.3f} pp   95% CI [{100*lo:.3f}, {100*hi:.3f}] pp")
print(f"Relative lift    {100*(p1/p0-1):.1f}%")
print(f"Simulation       {args.sims:,} draws under H0: share |z|>1.96 = "
      f"{np.mean(np.abs(sim_z) > 1.96):.4f}, max |z| = {np.abs(sim_z).max():.2f}, "
      f"observed z = {z:.2f}")

# 5. Figure: rates with 95% CIs, and the simulated z distribution
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
ci = [1.96 * np.sqrt(p * (1 - p) / n) * 100 for p, n in ((p0, n0), (p1, n1))]
a.bar(["PSA (control)", "Ad (treatment)"], [p0 * 100, p1 * 100], yerr=ci, capsize=6,
      color=["0.75", "#1F3A5F"], edgecolor="black", width=0.55)
a.set_ylabel("Conversion rate (%)"); a.set_title("Conversion by group, 95% CI")
for i, p in enumerate((p0, p1)):
    a.text(i, p * 100 + ci[i] + 0.06, f"{p:.2%}", ha="center")
a.set_ylim(0, 3.2)
b.hist(sim_z, bins=np.linspace(-4.5, 8.5, 53), color="0.75", edgecolor="white")
b.axvline(z, color="#1F3A5F", lw=2); b.axvline(1.96, color="black", ls="--", lw=1)
b.text(z - 0.15, b.get_ylim()[1] * 0.9, f"observed\nz = {z:.2f}", ha="right", color="#1F3A5F")
b.set_xlabel("z under H0"); b.set_ylabel("Simulated experiments")
b.set_title(f"{args.sims:,} simulated experiments under H0")
out = ROOT / "demo" / "demo_result.png"; out.parent.mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig(out, dpi=200, facecolor="white")
print(f"Saved {out.relative_to(ROOT)}")
