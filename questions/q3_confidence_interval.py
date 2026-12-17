"""Q3. How large is the lift? (95% confidence interval)

Method: difference in proportions with a 95% CI that uses the unpooled SE
(the interval does not assume H0): diff +/- 1.96 * SE.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, unpooled_se, header, line, answer, save,
                    Z_CRIT, NAVY, LIGHT)

df = load_data()
n1, x1, n0, x0 = arm_counts(df)
header(3, "How large is the lift?", "95% CI with the unpooled standard error")

def rate_ci(p, n):
    """p-hat +/- 1.96 * sqrt(p(1-p)/n) for one conversion rate."""
    h = Z_CRIT * np.sqrt(p * (1 - p) / n)
    return p - h, p + h

p1, p0 = x1 / n1, x0 / n0
diff = p1 - p0
se = unpooled_se(p1, n1, p0, n0)
lo, hi = diff - Z_CRIT * se, diff + Z_CRIT * se

for name, p, n in [("ad", p1, n1), ("PSA", p0, n0)]:
    a, b = rate_ci(p, n)
    line(f"Conversion rate, {name}", f"{p:.3%}  (95% CI {a:.3%} to {b:.3%})")
line("Unpooled SE of the difference", f"{se:.6f}")
line("Absolute lift", f"{diff * 100:.3f} pp   95% CI [{lo * 100:.3f}, {hi * 100:.3f}] pp")
line("Relative lift", f"{diff / p0:.1%}  (ratio p_ad / p_psa = {p1 / p0:.3f})")

answer(f"The ad raises conversion by {diff*100:.2f} percentage points, a {diff/p0:.0%} "
       f"relative lift. The whole 95% CI [{lo*100:.2f}, {hi*100:.2f}] pp is above zero.")

fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={"width_ratios": [1, 1.2]})
err = [Z_CRIT * np.sqrt(p * (1 - p) / n) * 100 for p, n in ((p0, n0), (p1, n1))]
a.bar(["PSA", "Ad"], [p0 * 100, p1 * 100], yerr=err, capsize=6, color=[LIGHT, NAVY], width=0.55)
for i, p in enumerate((p0, p1)):
    a.text(i, p * 100 + err[i] + 0.08, f"{p:.2%}", ha="center")
a.set_ylim(0, 3.2); a.set_ylabel("Conversion rate (%)"); a.set_title("Q3  Rates with 95% CIs")

xerr = [[(diff - lo) * 100], [(hi - diff) * 100]]
b.errorbar(diff * 100, 0, xerr=xerr, fmt="o", color=NAVY, capsize=6, ms=8, lw=2)
b.axvline(0, color="0.3", lw=0.8)
b.text(diff * 100, 0.25, f"+{diff*100:.2f} pp\n[{lo*100:.2f}, {hi*100:.2f}]",
       ha="center", color=NAVY)
b.set_xlim(-0.2, 1.2); b.set_ylim(-0.6, 0.8); b.set_yticks([])
b.set_xlabel("Ad - PSA (percentage points)"); b.set_title("Lift with 95% CI")
b.spines["left"].set_visible(False)
save(fig, "q3_confidence_interval")
