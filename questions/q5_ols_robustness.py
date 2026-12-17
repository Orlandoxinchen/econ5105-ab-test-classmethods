"""Q5. Is the result robust? (OLS with HC1 robust standard errors)

Method: linear probability model converted = b0 + b1*Ad + controls, estimated by
OLS in statsmodels with HC1 standard errors (HW5 Part 2). With no controls, b1 is
exactly p_ad - p_psa. Alternative sample: drop the top 1% of users by total ads.
"""
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from common import load_data, header, line, answer, save, NAVY, GREY

df = load_data()
df["ad"] = df.treat
header(5, "Is the result robust?", "OLS linear probability model, HC1 SEs (HW5 Part 2)")

specs = {
    "(1) no controls":          "converted ~ ad",
    "(2) + day dummies":        "converted ~ ad + C(day)",
    "(3) + day, hour dummies":  "converted ~ ad + C(day) + C(hour)",
    "(4) + log(total ads)*":    "converted ~ ad + C(day) + C(hour) + np.log(total_ads)",
}
cut = df.total_ads.quantile(0.99)
rows = []
print(f"  {'specification':<30}{'b(ad), pp':>10}{'HC1 SE':>9}{'95% CI':>18}")
for name, formula in list(specs.items()) + [("(5) drop top 1% of exposure", "converted ~ ad")]:
    data = df[df.total_ads <= cut] if name.startswith("(5)") else df
    m = smf.ols(formula, data=data).fit(cov_type="HC1")
    b, se = m.params["ad"] * 100, m.bse["ad"] * 100
    lo, hi = (m.conf_int().loc["ad"] * 100).tolist()
    rows.append((name, b, lo, hi))
    print(f"  {name:<30}{b:>10.3f}{se:>9.3f}      [{lo:.3f}, {hi:.3f}]")
print("  * total ads is recorded during the campaign (post-treatment): sensitivity check only")

answer("Yes. Day and hour controls move the estimate by less than 0.01 pp, and dropping "
       "heavy-exposure users gives 0.79 pp. Only the post-treatment control (4) lowers it.")

fig, ax = plt.subplots(figsize=(7, 3.2))
for i, (name, b, lo, hi) in enumerate(rows[::-1]):
    c = GREY if name.startswith("(4)") else NAVY
    ax.plot([lo, hi], [i, i], color=c, lw=2.2); ax.plot(b, i, "o", color=c, ms=7)
    ax.text(hi + 0.03, i, f"{b:.2f}", va="center", fontsize=9, color=c)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
ax.axvline(0, color="0.3", lw=0.8); ax.axvline(rows[0][1], color=NAVY, lw=0.8, ls=":")
ax.set_xlim(0, 1.15); ax.set_xlabel("Effect of the ad (percentage points), 95% CI")
ax.set_title("Q5  The estimate barely moves across specifications")
save(fig, "q5_ols")
