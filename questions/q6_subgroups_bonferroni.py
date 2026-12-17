"""Q6. Does the effect differ by day or time of day? (multiple testing)

Method: the Q2 z-test within each subgroup (7 days, 4 time blocks), with a
Bonferroni correction (alpha / m) because 11 tests are run. The night block
has only 1 PSA conversion, so its z-test is checked by simulation under H0.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, two_prop_z, unpooled_se, simulate_h0,
                    simulated_power, power_deltas, header, line, answer, save,
                    SEED, ALPHA, Z_CRIT, DAYS, NAVY, LIGHT)

df = load_data()
df["block"] = pd.cut(df.hour, [-1, 5, 11, 17, 23], labels=[
    "Night 0-5", "Morning 6-11", "Afternoon 12-17", "Evening 18-23"])
header(6, "Does the effect differ by day or time of day?", "z-test per subgroup + Bonferroni")

def subgroup_tests(col, levels):
    m = len(levels)                                   # tests in this family
    z_bonf = stats.norm.ppf(1 - ALPHA / (2 * m))      # Bonferroni critical value
    rows = []
    for lv in levels:
        n1, x1, n0, x0 = arm_counts(df[df[col] == lv])
        t = two_prop_z(x1, n1, x0, n0)
        rows.append(dict(level=lv, n1=n1, x1=x1, n0=n0, x0=x0,
                         diff=t["p1"] - t["p0"], se=unpooled_se(t["p1"], n1, t["p0"], n0),
                         z=t["z"], p=t["p"], p_bonf=min(1, t["p"] * m), z_bonf=z_bonf))
    return pd.DataFrame(rows)

blocks = list(df.block.cat.categories)
res = pd.concat([subgroup_tests("day", DAYS), subgroup_tests("block", blocks)])
print(f"  {'subgroup':<17}{'lift, pp':>9}{'z':>7}{'p':>10}{'Bonferroni p':>14}  significant?")
for r in res.itertuples():
    sig = "yes" if r.p_bonf < ALPHA else "no"
    print(f"  {r.level:<17}{r.diff * 100:>9.2f}{r.z:>7.2f}{r.p:>10.4f}{r.p_bonf:>14.4f}  {sig}")

# Night block: 735 PSA users and 1 conversion, so check the z-test by simulation.
# Same random stream as the paper: the Q2 and Q4 simulations come first.
N1, X1, N0, X0 = arm_counts(df)
np.random.seed(SEED)
simulate_h0(N1, N0, two_prop_z(X1, N1, X0, N0)["pbar"])
simulated_power(power_deltas(N1, N0, X0 / N0), N1, N0, X0 / N0)
night = res.set_index("level").loc["Night 0-5"]
pb = (night.x1 + night.x0) / (night.n1 + night.n0)
with np.errstate(divide="ignore", invalid="ignore"):
    sim_z = simulate_h0(int(night.n1), int(night.n0), pb)
print()
line("Night block (1 PSA conversion)", f"z-test p = {night.p:.4f}")
line("Simulation check under H0",
     f"P(|z| >= {night.z:.2f}) = {np.mean(np.abs(sim_z) >= abs(night.z)):.4f}")

n_day = (res.iloc[:7].p_bonf < ALPHA).sum()
n_blk = (res.iloc[7:].p_bonf < ALPHA).sum()
answer(f"The lift is positive in every subgroup. After Bonferroni, {n_day} of 7 days "
       f"(Mon-Wed) and {n_blk} of 4 time blocks are significant. Peak-exposure timing is "
       f"recorded after assignment, so these differences are exploratory.")

fig, ax = plt.subplots(figsize=(7, 4.2))
ys = np.r_[np.arange(10, 3, -1), np.arange(3, -1, -1) - 0.5]
for y, r in zip(ys, res.itertuples()):
    wide = [(r.diff - r.z_bonf * r.se) * 100, (r.diff + r.z_bonf * r.se) * 100]
    ci95 = [(r.diff - Z_CRIT * r.se) * 100, (r.diff + Z_CRIT * r.se) * 100]
    ax.plot(wide, [y, y], color=LIGHT, lw=5)
    ax.plot(ci95, [y, y], color=NAVY, lw=1.8)
    fill = NAVY if r.p_bonf < ALPHA else "white"
    ax.plot(r.diff * 100, y, "o", color=fill, mec=NAVY, ms=6)
ax.set_yticks(ys, res.level); ax.axvline(0, color="0.3", lw=0.8)
ax.set_xlabel("Ad - PSA (pp): dark = 95% CI, light = Bonferroni CI, filled = significant")
ax.set_title("Q6  Lift by day of peak exposure and by time of day")
save(fig, "q6_subgroups")
