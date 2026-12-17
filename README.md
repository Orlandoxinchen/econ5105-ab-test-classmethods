# Did the Ad Work? A Two-Proportion Test of a Marketing A/B Experiment

**ECON 5105 Final Project, Option 1** · Xinchen Leng · December 2026

Replication code, a quick demo, the paper (English and Chinese) and the slides for a randomized
experiment with 588,101 users: one group saw an advertisement, the other a public service
announcement (PSA). Did the ad raise the probability of buying?

![Experiment design: users are randomly assigned to an ad or a PSA; conversion is 2.55% vs 1.79%](figures/title_art.png)

**Answer: yes.** The ad raised conversion from **1.785%** to **2.555%**, a difference of
**0.769 percentage points** (95% CI [0.595, 0.943]), or a **43.1%** relative lift.
The two-proportion z-test gives **z = 7.37** (p = 1.7 × 10⁻¹³). That is about 769 extra
purchases per 100,000 users; roughly 30% of the ad group's purchases would not have happened
without the ad (relative to the PSA).

Every method is one used in the course homework (HW3–HW5): the pooled two-proportion z-test,
χ², a 95% CI with the unpooled standard error, a Monte Carlo simulation under H₀ with
`np.random.seed(42)`, the HW4 power and sample-size formulas, Welch's t-test, OLS with HC1
robust standard errors, and a Bonferroni correction.

---

---

## Run it

```bash
pip install -r requirements.txt
python questions/run_all.py          # all seven questions, about 12 seconds
python questions/q2_ztest.py         # or one question at a time
```

For a live presentation open [`Presentation_by_Question.ipynb`](Presentation_by_Question.ipynb):
one section per question, each with its code, printed answer and figure (already executed).
Each script prints its answer step by step and saves one figure to
[`questions/output/`](questions/output). The simulations use `np.random.seed(42)` and draw in the
same order as the paper, so every number matches the paper.

## Method

![Analysis pipeline: data, z-test and CI, simulation, power, OLS, subgroups with Bonferroni](figures/diag_pipeline.png)

![Identification: random assignment cuts the link from targeting and user interest to treatment](figures/diag_design.png)

Because the group is assigned at random, targeting and user interest cannot drive who sees the
ad, so the difference in conversion rates is the causal effect of the ad relative to the PSA.

## Seven questions, one script each

| | Question | Method (course homework) | Script |
|---|---|---|---|
| Q1 | Is the experiment well randomized? | Welch t-test (HW5 Q2), chi-square | [`q1_data_balance.py`](questions/q1_data_balance.py) |
| Q2 | Did the ad raise conversion? | two-proportion z-test (HW5 Q3), simulation under H0 | [`q2_ztest.py`](questions/q2_ztest.py) |
| Q3 | How large is the lift? | 95% CI, unpooled SE | [`q3_confidence_interval.py`](questions/q3_confidence_interval.py) |
| Q4 | Was the experiment large enough? | power, MDE, sample size (HW4) | [`q4_power_mde.py`](questions/q4_power_mde.py) |
| Q5 | Is the result robust? | OLS + HC1 SEs (HW5 Part 2) | [`q5_ols_robustness.py`](questions/q5_ols_robustness.py) |
| Q6 | Does the effect differ by day or time of day? | subgroup z-tests + Bonferroni | [`q6_subgroups_bonferroni.py`](questions/q6_subgroups_bonferroni.py) |
| Q7 | Is the effect economically meaningful? | lift per 100,000 users, break-even | [`q7_economic_significance.py`](questions/q7_economic_significance.py) |

Shared helpers (data loading, the z-test, the simulations, printing and plot style) are in
[`questions/common.py`](questions/common.py), so each script contains only its own question.

### Q1. Is the experiment well randomized?

**Answer.** Total ads are balanced (p = 0.83). The day and hour of peak exposure differ between arms, so Q5 adds day and hour controls to check that this does not drive the result.

![Q1 figure](questions/output/q1_balance.png)

```text
==========================================================================
 Q1  Is the experiment well randomized?
     Group sizes, Welch t-test (HW5 Q2), chi-square test of independence
==========================================================================
  Users                               588,101  (ad 564,577 = 96.0%, PSA 23,524 = 4.0%)
  Mean total ads (ad vs PSA)          24.82 vs 24.76
  Welch t-test                        t = 0.22, df = 25,608, p = 0.83
  Chi-square, day x arm               chi2(6) = 235.6, p = 4.8e-48
  Chi-square, hour x arm              chi2(23) = 192.3, p = 1.1e-28
--------------------------------------------------------------------------
  Answer: Total ads are balanced (p = 0.83). The day and hour of peak
          exposure differ between arms, so Q5 adds day and hour controls
          to check that this does not drive the result.
```

<details>
<summary><b>Code:</b> <code>questions/q1_data_balance.py</code> (click to expand)</summary>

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
```

</details>

### Q2. Did the ad raise conversion? (statistical significance)

**Answer.** Yes. z = 7.37 > 1.96 and p < 0.0001, so we reject H0. None of the 10,000 simulated experiments under H0 came close to the observed z.

![Q2 figure](questions/output/q2_ztest.png)

```text
==========================================================================
 Q2  Did the ad raise conversion?
     Two-proportion z-test, pooled p-hat (HW5 Q3)
==========================================================================
  Step 1  sample proportions          p_ad = 14,423/564,577 = 0.02555
                                      p_psa = 420/23,524 = 0.01785
  Step 2  pooled proportion           p-bar = 14,843/588,101 = 0.02524
  Step 3  pooled standard error       SE0 = 0.001044
  Step 4  test statistic              z = 0.00769 / 0.001044 = 7.37
          two-sided p-value           p = 1.7e-13
  Check   chi-square (= z^2)          chi2 = 54.32,  z^2 = 54.32
  Simulation under H0                 10,000 experiments, rejection rate = 0.0467
                                      largest |z| = 3.72  (observed z = 7.37)
--------------------------------------------------------------------------
  Answer: Yes. z = 7.37 > 1.96 and p < 0.0001, so we reject H0. None of
          the 10,000 simulated experiments under H0 came close to the
          observed z.
```

<details>
<summary><b>Code:</b> <code>questions/q2_ztest.py</code> (click to expand)</summary>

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
```

</details>

### Q3. How large is the lift? (95% confidence interval)

**Answer.** The ad raises conversion by 0.77 percentage points, a 43% relative lift. The whole 95% CI [0.60, 0.94] pp is above zero.

![Q3 figure](questions/output/q3_confidence_interval.png)

```text
==========================================================================
 Q3  How large is the lift?
     95% CI with the unpooled standard error
==========================================================================
  Conversion rate, ad                 2.555%  (95% CI 2.513% to 2.596%)
  Conversion rate, PSA                1.785%  (95% CI 1.616% to 1.955%)
  Unpooled SE of the difference       0.000889
  Absolute lift                       0.769 pp   95% CI [0.595, 0.943] pp
  Relative lift                       43.1%  (ratio p_ad / p_psa = 1.431)
--------------------------------------------------------------------------
  Answer: The ad raises conversion by 0.77 percentage points, a 43%
          relative lift. The whole 95% CI [0.60, 0.94] pp is above zero.
```

<details>
<summary><b>Code:</b> <code>questions/q3_confidence_interval.py</code> (click to expand)</summary>

```python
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
```

</details>

### Q4. Was the experiment large enough? (power and minimum detectable effect)

**Answer.** Yes. The design could detect lifts of 0.25 pp with 80% power; the observed 0.77 pp is three times larger, so power is essentially 1.

![Q4 figure](questions/output/q4_power.png)

```text
==========================================================================
 Q4  Was the experiment large enough?
     Power, MDE and sample size (HW4)
==========================================================================
  MDE at 80% power, 96/4 split        0.25 pp  (13.9% of the PSA rate)
  MDE, same N split 50/50             0.10 pp
  Power at the observed lift          > 0.999
  Users per arm needed (HW4 Q3)       5,622  (n = 5,621.5, rounded up)

  Simulated power check
    true lift (pp)   formula  simulated
              0.10     0.204      0.198
              0.20     0.620      0.582
              0.25     0.800      0.754
              0.30     0.924      0.900
  (simulation is a little lower: the test uses the pooled SE,
   which is larger than the unpooled SE with a 96/4 split)
--------------------------------------------------------------------------
  Answer: Yes. The design could detect lifts of 0.25 pp with 80% power;
          the observed 0.77 pp is three times larger, so power is
          essentially 1.
```

<details>
<summary><b>Code:</b> <code>questions/q4_power_mde.py</code> (click to expand)</summary>

```python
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
```

</details>

### Q5. Is the result robust? (OLS with HC1 robust standard errors)

**Answer.** Yes. Day and hour controls move the estimate by less than 0.01 pp, and dropping heavy-exposure users gives 0.79 pp. Only the post-treatment control (4) lowers it.

![Q5 figure](questions/output/q5_ols.png)

```text
==========================================================================
 Q5  Is the result robust?
     OLS linear probability model, HC1 SEs (HW5 Part 2)
==========================================================================
  specification                  b(ad), pp   HC1 SE            95% CI
  (1) no controls                    0.769    0.089      [0.595, 0.943]
  (2) + day dummies                  0.764    0.089      [0.590, 0.938]
  (3) + day, hour dummies            0.768    0.089      [0.594, 0.942]
  (4) + log(total ads)*              0.640    0.088      [0.468, 0.813]
  (5) drop top 1% of exposure        0.792    0.086      [0.624, 0.960]
  * total ads is recorded during the campaign (post-treatment): sensitivity check only
--------------------------------------------------------------------------
  Answer: Yes. Day and hour controls move the estimate by less than 0.01
          pp, and dropping heavy-exposure users gives 0.79 pp. Only the
          post-treatment control (4) lowers it.
```

<details>
<summary><b>Code:</b> <code>questions/q5_ols_robustness.py</code> (click to expand)</summary>

```python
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
```

</details>

### Q6. Does the effect differ by day or time of day? (multiple testing)

**Answer.** The lift is positive in every subgroup. After Bonferroni, 3 of 7 days (Mon-Wed) and 4 of 4 time blocks are significant. Peak-exposure timing is recorded after assignment, so these differences are exploratory.

![Q6 figure](questions/output/q6_subgroups.png)

```text
==========================================================================
 Q6  Does the effect differ by day or time of day?
     z-test per subgroup + Bonferroni
==========================================================================
  subgroup          lift, pp      z         p  Bonferroni p  significant?
  Monday                1.07   3.48    0.0005        0.0036  yes
  Tuesday               1.60   4.97    0.0000        0.0000  yes
  Wednesday             0.96   3.56    0.0004        0.0026  yes
  Thursday              0.14   0.59    0.5548        1.0000  no
  Friday                0.62   2.53    0.0116        0.0810  no
  Saturday              0.73   2.67    0.0075        0.0524  no
  Sunday                0.40   1.41    0.1572        1.0000  no
  Night 0-5             1.21   2.84    0.0045        0.0181  yes
  Morning 6-11          0.86   4.46    0.0000        0.0000  yes
  Afternoon 12-17       0.75   4.71    0.0000        0.0000  yes
  Evening 18-23         0.68   3.21    0.0013        0.0054  yes

  Night block (1 PSA conversion)      z-test p = 0.0045
  Simulation check under H0           P(|z| >= 2.84) = 0.0056
--------------------------------------------------------------------------
  Answer: The lift is positive in every subgroup. After Bonferroni, 3 of 7
          days (Mon-Wed) and 4 of 4 time blocks are significant.
          Peak-exposure timing is recorded after assignment, so these
          differences are exploratory.
```

<details>
<summary><b>Code:</b> <code>questions/q6_subgroups_bonferroni.py</code> (click to expand)</summary>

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
```

</details>

### Q7. Is the effect economically meaningful?

**Answer.** Yes. About 769 extra purchases per 100,000 users; roughly 30% of ad-arm purchases would not have happened with the PSA. The ad pays if profit per purchase exceeds about 130 times the extra cost per user.

![Q7 figure](questions/output/q7_economics.png)

```text
==========================================================================
 Q7  Is the effect economically meaningful?
     Lift per 100,000 users and break-even
==========================================================================
  Extra purchases per 100,000 users   769  (95% CI 595 to 943)
  Extra purchases in the ad arm       4,343 of 14,423
  Share caused by the ad              30%  (95% CI 23% to 37%)
  Break-even: profit / cost >         130  (at the CI lower bound: 168)
--------------------------------------------------------------------------
  Answer: Yes. About 769 extra purchases per 100,000 users; roughly 30% of
          ad-arm purchases would not have happened with the PSA. The ad
          pays if profit per purchase exceeds about 130 times the extra
          cost per user.
```

<details>
<summary><b>Code:</b> <code>questions/q7_economic_significance.py</code> (click to expand)</summary>

```python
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
```

</details>

<details>
<summary><b>Shared helpers:</b> <code>questions/common.py</code> (click to expand)</summary>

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


def answer(text):
    print("-" * WIDTH)
    for i, chunk in enumerate(_wrap(text, WIDTH - 10)):
        print(("  Answer: " if i == 0 else "          ") + chunk)
    print()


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

</details>

## What the experiment does not tell us

![The control group saw a PSA, so the estimate is ad vs. PSA, not ad vs. no ad](figures/diag_baseline.png)

The control group saw a PSA, not nothing, so the estimate is the effect of the ad relative to a
PSA. The data also have no prices or costs, so the break-even ratio above is a threshold, not a
profit estimate.

---

## Full replication

```bash
./reproduce.sh                  # PYTHON=/path/to/python ./reproduce.sh to pick an interpreter
```

[`reproduce.sh`](reproduce.sh) rebuilds everything from `data/marketing_AB.csv`:

| Step | Script | Writes |
|---|---|---|
| 1 | [`src/analysis.py`](src/analysis.py) | every statistic in the paper (`results/numbers.tex`, `numbers.json`, `results.json`), Tables 1-5, Figures 1-6 |
| 2 | [`questions/q1-q7`](questions) + [`build_presentation_notebook.py`](questions/build_presentation_notebook.py) | per-question outputs and figures, [`Presentation_by_Question.ipynb`](Presentation_by_Question.ipynb) |
| 3 | [`src/build_tables_zh.py`](src/build_tables_zh.py) | Chinese tables for the Chinese paper |
| 4 | [`src/build_diagrams.py`](src/build_diagrams.py), [`src/build_title_art.py`](src/build_title_art.py) | schematic diagrams and the cover illustration |
| 5 | [`src/build_notebook.py`](src/build_notebook.py) + `nbconvert` | [`Final_Project_Option1_AB_Test.ipynb`](Final_Project_Option1_AB_Test.ipynb), the full pipeline as a notebook |
| 6 | [`src/build_slides_diagrams.py`](src/build_slides_diagrams.py) | `slides/AB_Test_Presentation_Diagrams.pptx` |
| 7 | `tectonic` | `paper/paper.pdf`, `paper/paper_zh.pdf` |

The paper and slides contain no hand-typed statistics: they read `results/numbers.*`. Running
`reproduce.sh` from a clean copy gives byte-identical `results/` files.

## Repository

| Path | Contents |
|---|---|
| [`questions/`](questions) | one script per question, shared helpers, outputs and figures |
| [`Presentation_by_Question.ipynb`](Presentation_by_Question.ipynb) | presentation notebook, one section per question |
| [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper_zh.pdf`](paper/paper_zh.pdf) | paper in English and Chinese; Appendix A lists the code and output of each question in color |
| [`slides/AB_Test_Presentation_Diagrams.pdf`](slides/AB_Test_Presentation_Diagrams.pdf) | slides (PPTX with speaker notes alongside) |
| [`src/analysis.py`](src/analysis.py) · [`Final_Project_Option1_AB_Test.ipynb`](Final_Project_Option1_AB_Test.ipynb) | full pipeline that writes every number, table and figure in the paper |
| [`demo.py`](demo.py) | 3-second version of the headline test (Q2 + Q3) |
| [`reproduce.sh`](reproduce.sh) | full replication |
| [`figures/`](figures) · [`results/`](results) | paper figures and diagrams; every reported number and all tables |
| [`data/marketing_AB.csv`](data/marketing_AB.csv) | the data |

**Data:** Favio Vázquez (2021), *Marketing A/B Testing*, Kaggle,
<https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing>.
