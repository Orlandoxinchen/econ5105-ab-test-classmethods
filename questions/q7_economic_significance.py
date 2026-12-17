"""Q7. Is the effect economically meaningful?

Method: the lift and its 95% CI from Q3, expressed as extra purchases per 100,000
users, the share of ad-arm purchases caused by the ad, and the break-even ratio
of profit per purchase to cost per user (the data contain no prices or costs).
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, unpooled_se, header, line, answer, save,
                    Z_CRIT, NAVY, LIGHT)

df = load_data()
n1, x1, n0, x0 = arm_counts(df)
p1, p0 = x1 / n1, x0 / n0
diff = p1 - p0
se = unpooled_se(p1, n1, p0, n0)
lo, hi = diff - Z_CRIT * se, diff + Z_CRIT * se
header(7, "Is the effect economically meaningful?", "Lift per 100,000 users and break-even")

line("Extra purchases per 100,000 users",
     f"{diff * 1e5:,.0f}  (95% CI {lo * 1e5:,.0f} to {hi * 1e5:,.0f})")
line("Extra purchases in the ad arm", f"{diff * n1:,.0f} of {x1:,}")
line("Share caused by the ad",
     f"{diff * n1 / x1:.0%}  (95% CI {lo * n1 / x1:.0%} to {hi * n1 / x1:.0%})")
line("Break-even: profit / cost >", f"{1 / diff:.0f}  (at the CI lower bound: {1 / lo:.0f})")

answer(f"Yes. About {diff*1e5:,.0f} extra purchases per 100,000 users; roughly "
       f"{diff*n1/x1:.0%} of ad-arm purchases would not have happened with the PSA. The ad "
       f"pays if profit per purchase exceeds about {1/diff:.0f} times the extra cost per user.")

fig, ax = plt.subplots(figsize=(7, 2.8))
base, extra = p0 * 1e5, diff * 1e5
ax.barh(["PSA", "Ad"], [base, base], color=LIGHT)
ax.barh(["Ad"], [extra], left=[base], color=NAVY, xerr=[[extra - lo * 1e5], [hi * 1e5 - extra]],
        capsize=5)
ax.text(base / 2, 0, f"{base:,.0f}", ha="center", va="center")
ax.text(base / 2, 1, f"{base:,.0f}", ha="center", va="center")
ax.text(base + extra / 2, 1, f"+{extra:,.0f}", ha="center", va="center",
        color="white", fontweight="bold")
ax.text(base + 60, 0, "purchases that happen anyway", va="center", color="0.35", fontsize=10)
ax.text(base + hi * 1e5 + 60, 1, f"caused by the ad\n(95% CI {lo*1e5:,.0f} to {hi*1e5:,.0f})",
        va="center", color=NAVY, fontsize=10)
ax.set_xlabel("Purchases per 100,000 users"); ax.set_xlim(0, 3700)
ax.set_title("Q7  What the lift means per 100,000 users")
save(fig, "q7_economics")
