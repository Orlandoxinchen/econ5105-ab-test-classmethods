# Replication code: marketing A/B experiment (two-proportion test)

**ECON 5105 Final Project, Option 1** · Xinchen Leng · December 2026

This repository contains only the code and data needed to reproduce the analysis. No results,
figures or printed output are stored here: every number is computed when the code runs.

## Reproduce

```bash
pip install -r requirements.txt
./reproduce.sh                     # PYTHON=/path/to/python ./reproduce.sh to pick an interpreter
```

`reproduce.sh` runs, in order:

| Step | Script | Writes (not committed) |
|---|---|---|
| 1 | [`src/analysis.py`](src/analysis.py) | `results/` (all statistics and Tables 1-5), `figures/` |
| 2 | [`questions/run_all.py`](questions/run_all.py) | `questions/output/`: printed output and one figure per question |
| 3 | [`src/build_tables_zh.py`](src/build_tables_zh.py) | `results/tables_zh/` |
| 4 | [`demo.py`](demo.py) | `demo/demo_result.png` |
| 5 | `nbconvert` on the two notebooks | executed notebooks in `output/` |

One question at a time:

```bash
python questions/q2_ztest.py
```

Simulations use `np.random.seed(42)` and draw in a fixed order, so repeated runs give identical numbers.

## Code by question

| | Question | Method (course homework) | Script |
|---|---|---|---|
| Q1 | Is the experiment well randomized? | Welch t-test (HW5 Q2), chi-square | [`q1_data_balance.py`](questions/q1_data_balance.py) |
| Q2 | Did the ad raise conversion? | two-proportion z-test (HW5 Q3), simulation under H0 | [`q2_ztest.py`](questions/q2_ztest.py) |
| Q3 | How large is the lift? | 95% CI, unpooled SE | [`q3_confidence_interval.py`](questions/q3_confidence_interval.py) |
| Q4 | Was the experiment large enough? | power, MDE, sample size (HW4) | [`q4_power_mde.py`](questions/q4_power_mde.py) |
| Q5 | Is the result robust? | OLS + HC1 SEs (HW5 Part 2) | [`q5_ols_robustness.py`](questions/q5_ols_robustness.py) |
| Q6 | Does the effect differ by day or time of day? | subgroup z-tests + Bonferroni | [`q6_subgroups_bonferroni.py`](questions/q6_subgroups_bonferroni.py) |
| Q7 | Is the effect economically meaningful? | lift per 100,000 users, break-even | [`q7_economic_significance.py`](questions/q7_economic_significance.py) |

Shared helpers (data loading, the z-test, simulations, printing and plot style) are in
[`questions/common.py`](questions/common.py). [`src/analysis.py`](src/analysis.py) is the full
pipeline in one file; [`Final_Project_Option1_AB_Test.ipynb`](Final_Project_Option1_AB_Test.ipynb)
and [`Presentation_by_Question.ipynb`](Presentation_by_Question.ipynb) are the same code as
notebooks, stored without output (regenerate them with
[`src/build_notebook.py`](src/build_notebook.py) and
[`questions/build_presentation_notebook.py`](questions/build_presentation_notebook.py) after editing the scripts).

## Code

The complete code for each question is shown below; run it to get the results.
Every script loads the data and helpers from [`questions/common.py`](questions/common.py) (listed last).

### Q1. Is the experiment well randomized?

[`questions/q1_data_balance.py`](questions/q1_data_balance.py)

```python
"""Q1. Is the experiment well randomized?

Method: sample counts by arm; Welch's t-test on total ads (HW5 Q2);
chi-square tests of independence for the day and hour of peak exposure.
These covariates are recorded during the campaign, so they are diagnostics only.
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from common import load_data, arm_counts, header, line, save, DAYS, NAVY, LIGHT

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
```

### Q2. Did the ad raise conversion? (statistical significance)

[`questions/q2_ztest.py`](questions/q2_ztest.py)

```python
"""Q2. Did the ad raise conversion? (statistical significance)

Method: two-proportion z-test with the pooled proportion (HW5 Q3), the same test
as chi-square on the 2x2 table (chi2 = z^2), and a Monte Carlo check of the test
under H0 with np.random.seed(42) (HW3/HW4).
H0: p_ad = p_psa   vs   H1: p_ad != p_psa,   alpha = 0.05.
"""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, two_prop_z, simulate_h0, header, line,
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
```

### Q3. How large is the lift? (95% confidence interval)

[`questions/q3_confidence_interval.py`](questions/q3_confidence_interval.py)

```python
"""Q3. How large is the lift? (95% confidence interval)

Method: difference in proportions with a 95% CI that uses the unpooled SE
(the interval does not assume H0): diff +/- 1.96 * SE.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, unpooled_se, header, line, save,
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
```

### Q4. Was the experiment large enough? (power and minimum detectable effect)

[`questions/q4_power_mde.py`](questions/q4_power_mde.py)

```python
"""Q4. Was the experiment large enough? (power and minimum detectable effect)

Method: closed-form power 1 - Phi(1.96 - delta/SE) (HW4 Part 2), the minimum
detectable effect (MDE) at 80% power, the HW4 Q3 sample-size formula
n = (z_a/2 + z_b)^2 [p0 q0 + p1 q1] / delta^2, and simulated power as a check.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, two_prop_z, simulate_h0, simulated_power,
                    power_deltas, power_formula, mde, header, line, save,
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
```

### Q5. Is the result robust? (OLS with HC1 robust standard errors)

[`questions/q5_ols_robustness.py`](questions/q5_ols_robustness.py)

```python
"""Q5. Is the result robust? (OLS with HC1 robust standard errors)

Method: linear probability model converted = b0 + b1*Ad + controls, estimated by
OLS in statsmodels with HC1 standard errors (HW5 Part 2). With no controls, b1 is
exactly p_ad - p_psa. Alternative sample: drop the top 1% of users by total ads.
"""
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from common import load_data, header, line, save, NAVY, GREY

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
```

### Q6. Does the effect differ by day or time of day? (multiple testing)

[`questions/q6_subgroups_bonferroni.py`](questions/q6_subgroups_bonferroni.py)

```python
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
                    simulated_power, power_deltas, header, line, save,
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

# Night block: few PSA conversions, so check the z-test by simulation.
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
line(f"Night block (PSA conversions = {int(night.x0)})", f"z-test p = {night.p:.4f}")
line("Simulation check under H0",
     f"P(|z| >= {night.z:.2f}) = {np.mean(np.abs(sim_z) >= abs(night.z)):.4f}")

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
```

### Q7. Is the effect economically meaningful?

[`questions/q7_economic_significance.py`](questions/q7_economic_significance.py)

```python
"""Q7. Is the effect economically meaningful?

Method: the lift and its 95% CI from Q3, expressed as extra purchases per 100,000
users, the share of ad-arm purchases caused by the ad, and the break-even ratio
of profit per purchase to cost per user (the data contain no prices or costs).
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (load_data, arm_counts, unpooled_se, header, line, save,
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
```

### Shared helpers

[`questions/common.py`](questions/common.py)

```python
"""Shared helpers for the question scripts: data, plot style, printing, simulations.

Every question script imports this file, so each script only contains the code
for its own question.
"""
import pathlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
try:
    get_ipython  # noqa: F821  (defined only inside IPython / Jupyter)
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")      # command line: write files, no window
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "marketing_AB.csv"
OUT = ROOT / "questions" / "output"
OUT.mkdir(exist_ok=True)

ALPHA = 0.05
Z_CRIT = 1.96          # z_{0.025}: two-sided 5% test
Z_POWER = 0.84         # z_{0.20}: 80% power (HW4 Q3)
N_SIM = 10_000         # simulated experiments
SEED = 42              # same seed as the homework simulations
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

NAVY, GREY, LIGHT = "#1F3A5F", "0.45", "0.80"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ---------- data ----------
def load_data():
    """One row per user. treat = 1 for the ad arm, 0 for the PSA arm."""
    raw = pd.read_csv(DATA)
    df = raw.rename(columns={"user id": "user_id", "test group": "group",
                             "total ads": "total_ads", "most ads day": "day",
                             "most ads hour": "hour"}).drop(columns="Unnamed: 0")
    df["converted"] = df["converted"].astype(int)
    df["treat"] = (df["group"] == "ad").astype(int)
    df["day"] = pd.Categorical(df["day"], DAYS, ordered=True)
    return df


def arm_counts(df):
    """(n1, x1, n0, x0): users and conversions in the ad (1) and PSA (0) arms."""
    ad, psa = df[df.treat == 1], df[df.treat == 0]
    return len(ad), int(ad.converted.sum()), len(psa), int(psa.converted.sum())


# ---------- tests ----------
def two_prop_z(x1, n1, x0, n0):
    """Two-proportion z-test with the pooled proportion under H0 (HW5 Q3)."""
    p1, p0 = x1 / n1, x0 / n0
    pbar = (x1 + x0) / (n1 + n0)
    se_pool = np.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se_pool
    p_two = 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(p1=p1, p0=p0, pbar=pbar, se_pool=se_pool, z=z, p=p_two)


def unpooled_se(p1, n1, p0, n0):
    """SE of p1 - p0 without assuming H0: used for confidence intervals."""
    return np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)


# ---------- simulations (one random stream, in the same order as the paper) ----------
def simulate_h0(n1, n0, pbar):
    """z statistics of N_SIM experiments in which both arms convert at pbar (H0 true)."""
    x1 = np.random.binomial(n1, pbar, size=N_SIM)
    x0 = np.random.binomial(n0, pbar, size=N_SIM)
    pool = (x1 + x0) / (n1 + n0)
    return (x1 / n1 - x0 / n0) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n0))


def se_diff(pc, delta, nt, nc):
    pt = pc + delta
    return np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)


def power_formula(delta, nt, nc, pc):
    """Closed-form power of the two-sided 5% test: 1 - Phi(1.96 - delta / SE) (HW4 Part 2)."""
    return 1 - stats.norm.cdf(Z_CRIT - delta / se_diff(pc, delta, nt, nc))


def mde(nt, nc, pc):
    """Smallest lift with 80% power: delta = (1.96 + 0.84) * SE(delta), solved by iteration."""
    d = (Z_CRIT + Z_POWER) * se_diff(pc, 0.0, nt, nc)
    for _ in range(50):
        d = (Z_CRIT + Z_POWER) * se_diff(pc, d, nt, nc)
    return d


def simulated_power(deltas, n1, n0, p0):
    """Share of N_SIM simulated experiments with |z| > 1.96 when the true lift is delta."""
    out = []
    for d in deltas:
        xa = np.random.binomial(n1, p0 + d, size=N_SIM)
        xp = np.random.binomial(n0, p0, size=N_SIM)
        pb = (xa + xp) / (n1 + n0)
        zs = (xa / n1 - xp / n0) / np.sqrt(pb * (1 - pb) * (1 / n1 + 1 / n0))
        out.append(float(np.mean(np.abs(zs) > Z_CRIT)))
    return out


def power_deltas(n1, n0, p0):
    """True lifts used for the simulated power check (the third one is the MDE)."""
    return [0.001, 0.002, float(mde(n1, n0, p0)), 0.003]


# ---------- printing and figures ----------
WIDTH = 74

def header(number, question, method):
    print("=" * WIDTH)
    print(f" Q{number}  {question}")
    print(f"     {method}")
    print("=" * WIDTH)


def line(label, value):
    print(f"  {label:<36}{value}")


def _wrap(text, width):
    words, rows, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            rows.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    return rows + [cur]


def save(fig, name):
    """Save to questions/output/<name>.png, and show it when run inside a notebook."""
    path = OUT / f"{name}.png"
    fig.savefig(path, facecolor="white")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close(fig)
    print(f"  Figure saved: {path.relative_to(ROOT)}\n")
```

## Repository

| Path | Contents |
|---|---|
| [`data/marketing_AB.csv`](data/marketing_AB.csv) | the data |
| [`src/`](src) | full analysis pipeline, notebook builder, Chinese table builder |
| [`questions/`](questions) | one script per question and shared helpers |
| [`demo.py`](demo.py) | short version of the headline test |
| [`reproduce.sh`](reproduce.sh) | runs everything |

**Data:** Favio Vázquez (2021), *Marketing A/B Testing*, Kaggle,
<https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing>.
