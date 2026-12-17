"""Q1. Is the experiment well randomized?

Method: sample counts by arm; Welch's t-test on total ads (HW5 Q2);
chi-square tests of independence for the day and hour of peak exposure.
These covariates are recorded during the campaign, so they are diagnostics only.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from common import load_data, arm_counts, header, line, answer, save, DAYS, NAVY, LIGHT

df = load_data()
n1, x1, n0, x0 = arm_counts(df)
header(1, "Is the experiment well randomized?",
       "Group sizes, Welch t-test (HW5 Q2), chi-square test of independence")

# Data checks: no missing values, one row per user
assert df.isna().sum().sum() == 0 and not df.user_id.duplicated().any()
line("Users", f"{n1 + n0:,}  (ad {n1:,} = {n1/(n1+n0):.1%}, PSA {n0:,} = {n0/(n1+n0):.1%})")

# Total ads seen: Welch t-test (unequal variances, unequal n)
a, p = df.loc[df.treat == 1, "total_ads"], df.loc[df.treat == 0, "total_ads"]
welch = stats.ttest_ind(a, p, equal_var=False)
v1, v0 = a.var() / len(a), p.var() / len(p)
dof = (v1 + v0) ** 2 / (v1 ** 2 / (len(a) - 1) + v0 ** 2 / (len(p) - 1))   # Welch-Satterthwaite
line("Mean total ads (ad vs PSA)", f"{a.mean():.2f} vs {p.mean():.2f}")
line("Welch t-test", f"t = {welch.statistic:.2f}, df = {dof:,.0f}, p = {welch.pvalue:.2f}")

# Day and hour of peak exposure: chi-square test of independence
for col in ["day", "hour"]:
    chi2, pval, k, _ = stats.chi2_contingency(pd.crosstab(df[col], df.group))
    line(f"Chi-square, {col} x arm", f"chi2({k}) = {chi2:.1f}, p = {pval:.1e}")

answer("Total ads are balanced (p = 0.83). The day and hour of peak exposure differ "
       "between arms, so Q5 adds day and hour controls to check that this does not "
       "drive the result.")

share = pd.crosstab(df.day, df.group, normalize="columns").loc[DAYS] * 100
fig, ax = plt.subplots(figsize=(7, 3.2))
xs, w = np.arange(7), 0.38
ax.bar(xs - w / 2, share["ad"], w, color=NAVY, label=f"Ad (n = {n1:,})")
ax.bar(xs + w / 2, share["psa"], w, color=LIGHT, edgecolor="0.4", label=f"PSA (n = {n0:,})")
ax.set_xticks(xs, [d[:3] for d in DAYS]); ax.set_ylabel("Share of arm (%)")
ax.set_title("Q1  Day on which each user saw the most ads")
ax.legend(ncol=2, loc="upper left")
ax.set_ylim(0, 21)
save(fig, "q1_balance")
