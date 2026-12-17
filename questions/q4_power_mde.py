"""Q4. Was the experiment large enough? (power and minimum detectable effect)

Method: closed-form power 1 - Phi(1.96 - delta/SE) (HW4 Part 2), the minimum
detectable effect (MDE) at 80% power, the HW4 Q3 sample-size formula
n = (z_a/2 + z_b)^2 [p0 q0 + p1 q1] / delta^2, and simulated power as a check.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, two_prop_z, simulate_h0, simulated_power,
                    power_deltas, power_formula, mde, header, line, answer, save,
                    SEED, N_SIM, Z_CRIT, Z_POWER, NAVY, GREY)

df = load_data()
n1, x1, n0, x0 = arm_counts(df)
p1, p0 = x1 / n1, x0 / n0
diff = p1 - p0
half = (n1 + n0) / 2                      # the same N split 50/50
header(4, "Was the experiment large enough?", "Power, MDE and sample size (HW4)")

m, m_eq = mde(n1, n0, p0), mde(half, half, p0)
pw = power_formula(diff, n1, n0, p0)
n_req = (Z_CRIT + Z_POWER) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / diff ** 2
line("MDE at 80% power, 96/4 split", f"{m * 100:.2f} pp  ({m / p0:.1%} of the PSA rate)")
line("MDE, same N split 50/50", f"{m_eq * 100:.2f} pp")
line("Power at the observed lift", "> 0.999" if pw > 0.999 else f"{pw:.3f}")
line("Users per arm needed (HW4 Q3)", f"{np.ceil(n_req):,.0f}  (n = {n_req:,.1f}, rounded up)")

# Simulated power. The paper uses one random stream and the Q2 simulation
# comes first, so it is repeated here to reproduce the paper's numbers exactly.
np.random.seed(SEED)
simulate_h0(n1, n0, two_prop_z(x1, n1, x0, n0)["pbar"])
deltas = power_deltas(n1, n0, p0)
sims = simulated_power(deltas, n1, n0, p0)
print(f"\n  Simulated power check\n  {'true lift (pp)':>16}{'formula':>10}{'simulated':>11}")
for d, s in zip(deltas, sims):
    print(f"  {d * 100:>16.2f}{power_formula(d, n1, n0, p0):>10.3f}{s:>11.3f}")
print("  (simulation is a little lower: the test uses the pooled SE,")
print("   which is larger than the unpooled SE with a 96/4 split)")

answer(f"Yes. The design could detect lifts of {m*100:.2f} pp with 80% power; the "
       f"observed {diff*100:.2f} pp is three times larger, so power is essentially 1.")

grid = np.linspace(0, 0.009, 300)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(grid * 100, power_formula(grid, n1, n0, p0), color=NAVY, lw=2,
        label="96/4 split (actual)")
ax.plot(grid * 100, power_formula(grid, half, half, p0), color=GREY, ls="--", lw=1.5,
        label="50/50 split, same N")
ax.plot([d * 100 for d in deltas], sims, "o", mfc="white", mec=NAVY,
        label=f"simulated ({N_SIM:,} reps)")
ax.axhline(0.8, color="0.6", lw=0.8)
ax.axvline(diff * 100, color=NAVY, lw=0.8, ls=":")
ax.text(diff * 100 - 0.015, 0.45, f"observed lift\n{diff*100:.2f} pp",
        color=NAVY, fontsize=9, ha="right")
ax.text(0.45, 0.82, "80% power", fontsize=9, color="0.4")
ax.set_xlabel("True lift (percentage points)"); ax.set_ylabel("Power")
ax.set_xlim(0, 0.9); ax.set_ylim(0, 1.03)
ax.set_title("Q4  Power of the design")
ax.legend(loc="lower right", bbox_to_anchor=(0.84, 0.02), fontsize=9)
save(fig, "q4_power")
