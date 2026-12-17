"""Q2. Did the ad raise conversion? (statistical significance)

Method: two-proportion z-test with the pooled proportion (HW5 Q3), the same test
as chi-square on the 2x2 table (chi2 = z^2), and a Monte Carlo check of the test
under H0 with np.random.seed(42) (HW3/HW4).
H0: p_ad = p_psa   vs   H1: p_ad != p_psa,   alpha = 0.05.
"""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, two_prop_z, simulate_h0, header, line, answer,
                    save, SEED, N_SIM, Z_CRIT, NAVY, LIGHT)

df = load_data()
n1, x1, n0, x0 = arm_counts(df)
header(2, "Did the ad raise conversion?", "Two-proportion z-test, pooled p-hat (HW5 Q3)")

# Step by step, as in the hand calculation
t = two_prop_z(x1, n1, x0, n0)
line("Step 1  sample proportions", f"p_ad = {x1:,}/{n1:,} = {t['p1']:.5f}")
line("", f"p_psa = {x0:,}/{n0:,} = {t['p0']:.5f}")
line("Step 2  pooled proportion", f"p-bar = {x1 + x0:,}/{n1 + n0:,} = {t['pbar']:.5f}")
line("Step 3  pooled standard error", f"SE0 = {t['se_pool']:.6f}")
line("Step 4  test statistic", f"z = {t['p1'] - t['p0']:.5f} / {t['se_pool']:.6f} = {t['z']:.2f}")
line("        two-sided p-value", f"p = {t['p']:.1e}")

# Same test as chi-square on the 2x2 table
chi2 = stats.chi2_contingency([[x1, n1 - x1], [x0, n0 - x0]], correction=False)[0]
line("Check   chi-square (= z^2)", f"chi2 = {chi2:.2f},  z^2 = {t['z'] ** 2:.2f}")

# Simulation: 10,000 experiments in which H0 is true
np.random.seed(SEED)
sim_z = simulate_h0(n1, n0, t["pbar"])
reject = np.mean(np.abs(sim_z) > Z_CRIT)
line("Simulation under H0", f"{N_SIM:,} experiments, rejection rate = {reject:.4f}")
line("", f"largest |z| = {np.abs(sim_z).max():.2f}  (observed z = {t['z']:.2f})")

answer(f"Yes. z = {t['z']:.2f} > 1.96 and p < 0.0001, so we reject H0. None of the "
       f"{N_SIM:,} simulated experiments under H0 came close to the observed z.")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(sim_z, bins=np.linspace(-4.5, 8.5, 53), color=LIGHT, edgecolor="white",
        label=f"{N_SIM:,} simulated experiments under H0")
ax.axvline(Z_CRIT, color="0.3", ls="--", lw=1, label="critical value 1.96")
ax.axvline(t["z"], color=NAVY, lw=2.5, label=f"observed z = {t['z']:.2f}")
ax.set_xlabel("z statistic"); ax.set_ylabel("Experiments")
ax.set_title("Q2  The observed z is far outside what chance produces")
ax.set_ylim(0, 1450)
ax.legend(loc="upper left", fontsize=9)
save(fig, "q2_ztest")
