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

## Quick demo (about 3 seconds)

```bash
pip install -r requirements.txt
python demo.py
```

[`demo.py`](demo.py) runs the paper's headline test step by step, in the same order as the hand
calculation in the paper, and saves [`demo/demo_result.png`](demo/demo_result.png):

```
Users            ad   564,577   psa  23,524
Conversions      ad    14,423   psa     420
Conversion rate  ad    2.555%   psa  1.785%
Pooled p-bar     0.02524
Pooled SE        0.001044
z                7.37   (two-sided p = 1.7e-13)
Difference       0.769 pp   95% CI [0.595, 0.943] pp
Relative lift    43.1%
Simulation       10,000 draws under H0: share |z|>1.96 = 0.0467, max |z| = 3.72, observed z = 7.37
```

![Demo output: conversion rates with 95% CIs, and the observed z far outside 10,000 simulated experiments under H0](demo/demo_result.png)

Under H₀ the simulated test rejects 4.67% of the time (close to the nominal 5%), and the largest
of 10,000 simulated |z| values is 3.72. The observed z = 7.37 is far outside that range.

## Full replication

```bash
pip install -r requirements.txt
./reproduce.sh                  # PYTHON=/path/to/python ./reproduce.sh to pick an interpreter
```

[`reproduce.sh`](reproduce.sh) rebuilds everything from `data/marketing_AB.csv`:

| Step | Script | Writes |
|---|---|---|
| 1 | [`src/analysis.py`](src/analysis.py) | every statistic (`results/numbers.tex`, `numbers.json`, `results.json`), Tables 1–5, Figures 1–6 |
| 2 | [`src/build_tables_zh.py`](src/build_tables_zh.py) | Chinese tables for the Chinese paper |
| 3 | [`src/build_diagrams.py`](src/build_diagrams.py), [`src/build_title_art.py`](src/build_title_art.py) | schematic diagrams and the cover illustration |
| 4 | [`src/build_notebook.py`](src/build_notebook.py) + `nbconvert` | [`Final_Project_Option1_AB_Test.ipynb`](Final_Project_Option1_AB_Test.ipynb), executed with outputs |
| 5 | [`src/build_slides_diagrams.py`](src/build_slides_diagrams.py) | `slides/AB_Test_Presentation_Diagrams.pptx` |
| 6 | `tectonic` | `paper/paper.pdf`, `paper/paper_zh.pdf` |

The paper and slides contain no hand-typed statistics: they read `results/numbers.*`. Running
`reproduce.sh` from a clean copy gives byte-identical `results/` files.

## Method

![Analysis pipeline: data, z-test and CI, simulation, power, OLS, subgroups with Bonferroni](figures/diag_pipeline.png)

![Identification: random assignment cuts the link from targeting and user interest to treatment](figures/diag_design.png)

Because the group is assigned at random, targeting and user interest cannot drive who sees the
ad, so the difference in conversion rates is the causal effect of the ad relative to the PSA.

## Core code

Excerpts from [`src/analysis.py`](src/analysis.py), copied verbatim. The full script (608 lines)
and the executed notebook contain every step, table and figure; both papers list the complete
code (`demo.py` and `src/analysis.py`) with syntax highlighting in Appendix A.

**1. Two-proportion z-test with the pooled proportion (HW5 Q3)**

```python
def two_prop_z(x1, n1, x0, n0):
    """Two-proportion z-test exactly as in HW5 Q3: pooled p-hat under H0."""
    p1, p0 = x1 / n1, x0 / n0
    pbar = (x1 + x0) / (n1 + n0)
    se_pool = np.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se_pool
    p_two = 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(p1=p1, p0=p0, pbar=pbar, se_pool=se_pool, z=z, p_two=p_two,
                p_one=1 - stats.norm.cdf(z))
```

**2. Main test, 95% CI with the unpooled SE, and χ² = z²**

```python
T = two_prop_z(x1, n1, x0, n0)
diff = p1 - p0
se_unpooled = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
ci = (diff - Z_CRIT * se_unpooled, diff + Z_CRIT * se_unpooled)
# chi-square on the 2x2 table (no continuity correction) equals z^2
tab2 = np.array([[x1, n1 - x1], [x0, n0 - x0]])
chi2_nc, p_chi, _, expected = stats.chi2_contingency(tab2, correction=False)
R.update(pbar=T["pbar"], se_pool=T["se_pool"], z=T["z"], p_z=T["p_two"], p_z_one=T["p_one"],
         diff=diff, se_diff=se_unpooled, ci_lo=ci[0], ci_hi=ci[1],
         chi2=chi2_nc, p_chi2=p_chi, min_expected=float(expected.min()),
         lift=diff / p0, rr=p1 / p0)
```

**3. Simulation of the test under H₀ (HW3/HW4, `np.random.seed(42)`)**

```python
N_SIM = 10_000
sim_x1 = np.random.binomial(n1, T["pbar"], size=N_SIM)
sim_x0 = np.random.binomial(n0, T["pbar"], size=N_SIM)
sim_p1, sim_p0 = sim_x1 / n1, sim_x0 / n0
sim_pool = (sim_x1 + sim_x0) / (n1 + n0)
sim_z = (sim_p1 - sim_p0) / np.sqrt(sim_pool * (1 - sim_pool) * (1 / n1 + 1 / n0))
R["sim_n"] = N_SIM
R["sim_type1"] = float(np.mean(np.abs(sim_z) > Z_CRIT))
R["sim_type1_mcse"] = float(np.sqrt(0.05 * 0.95 / N_SIM))
R["sim_n_extreme"] = int(np.sum(np.abs(sim_z) >= abs(T["z"])))
R["sim_max_absz"] = float(np.abs(sim_z).max())
R["sim_p"] = (R["sim_n_extreme"] + 1) / (N_SIM + 1)
```

**4. Power and minimum detectable effect (HW4 formulas)**

```python
def se_diff(pc, delta, nt, nc):
    pt = pc + delta
    return np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)

def power(delta, nt, nc, pc=p0):
    return 1 - stats.norm.cdf(Z_CRIT - delta / se_diff(pc, delta, nt, nc))

def mde(nt, nc, pc=p0):
    d = (Z_CRIT + Z_POWER) * se_diff(pc, 0.0, nt, nc)      # start from the SE at delta = 0
    for _ in range(50):                                       # fixed-point: p1 = p0 + delta
        d = (Z_CRIT + Z_POWER) * se_diff(pc, d, nt, nc)
    return d

n_half = (n1 + n0) / 2
R["mde"] = mde(n1, n0); R["mde_rel"] = R["mde"] / p0
R["mde_5050"] = mde(n_half, n_half); R["mde_5050_rel"] = R["mde_5050"] / p0
R["power_obs"] = float(power(diff, n1, n0))
R["delta_obs"] = float(diff / se_diff(p0, diff, n1, n0))
# HW4 Q3 formula: users per group (equal groups) to detect the observed lift
num = (Z_CRIT + Z_POWER) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1))
R["n_req_equal"] = num / diff ** 2
```

**5. OLS linear probability model with HC1 robust standard errors (HW5 Part 2)**

```python
specs = {
    "(1) No controls": "converted ~ treat",
    "(2) + day FE": "converted ~ treat + C(day)",
    "(3) + day, hour FE": "converted ~ treat + C(day) + C(hour)",
    "(4) + log total ads": "converted ~ treat + C(day) + C(hour) + np.log(total_ads)",
}
lpm = {k: smf.ols(f, data=df).fit(cov_type="HC1") for k, f in specs.items()}
R["lpm"] = {k: dict(b=float(m.params["treat"]), se=float(m.bse["treat"]),
```

**6. Subgroups with a Bonferroni correction**

```python
def subgroup(col, levels):
    rows = []
    for lv in levels:
        s = df[df[col] == lv]
        xa, na = int(s.loc[s.treat == 1, "converted"].sum()), int((s.treat == 1).sum())
        xp, np_ = int(s.loc[s.treat == 0, "converted"].sum()), int((s.treat == 0).sum())
        t_ = two_prop_z(xa, na, xp, np_)
        se_ = np.sqrt(t_["p1"] * (1 - t_["p1"]) / na + t_["p0"] * (1 - t_["p0"]) / np_)
        rows.append(dict(level=lv, n_ad=na, n_psa=np_, x_ad=xa, x_psa=xp, p_ad=t_["p1"], p_psa=t_["p0"],
                         diff=t_["p1"] - t_["p0"], se=se_, z=t_["z"], p=t_["p_two"],
                         exp_psa=np_ * t_["pbar"]))
    out = pd.DataFrame(rows)
    m = len(out)
    out["p_bonf"] = np.minimum(1, out.p * m)
    zb = stats.norm.ppf(1 - ALPHA / (2 * m))
    out["lo"], out["hi"] = out["diff"] - Z_CRIT * out.se, out["diff"] + Z_CRIT * out.se
    out["lo_bonf"], out["hi_bonf"] = out["diff"] - zb * out.se, out["diff"] + zb * out.se
    return out, zb

```

## Results

### Main test

![Figure 1: conversion rates by group, and the simulated z distribution under H0](figures/fig1_primary.png)

|  | Ad | PSA |
|---|---:|---:|
| Users | 564,577 | 23,524 |
| Conversions | 14,423 | 420 |
| Conversion rate | 2.555% | 1.785% |
| Difference (pp), 95% CI | 0.769 [0.595, 0.943] | |
| z (pooled SE), p | 7.37, 1.7 × 10⁻¹³ | |
| χ² (= z²) | 54.32 | |

### Power

![Figure 5: power curves for the 96/4 split and a balanced 50/50 design](figures/fig5_power.png)

With the 96/4 split the minimum detectable effect at 80% power is 0.25 pp; a balanced design
of the same size would detect 0.10 pp. The observed 0.77 pp is far above both.

### Robustness: OLS linear probability model, HC1 standard errors

![Coefficient plot: the ad effect is about 0.77 pp across specifications](figures/diag_estimates.png)

| | (1) | (2) | (3) | (4) |
|---|---:|---:|---:|---:|
| Ad (vs. PSA), pp | 0.769 | 0.764 | 0.768 | 0.640 |
| | (0.089) | (0.089) | (0.089) | (0.088) |
| Day-of-week dummies | | Yes | Yes | Yes |
| Hour-of-day dummies | | | Yes | Yes |
| log(total ads) | | | | Yes |

Dropping the 1% of users with the most ad exposure gives 0.792 pp [0.624, 0.960].
Specification (4) conditions on the number of impressions, which is determined during the
campaign (a post-treatment "bad control"), so it is shown only as a sensitivity check; (1)–(3)
are the main estimates.

### Subgroups

![Figure 4: the ad effect by day of week and time of day, with Bonferroni-adjusted tests](figures/fig4_heterogeneity.png)

After a Bonferroni correction the effect is significant on 3 of 7 days (Monday–Wednesday) and
in all 4 time blocks. The point estimate is positive in every subgroup. Exposure timing is
recorded after assignment, so these differences are exploratory.

### Economic size

![Out of 100 ad-group purchases, about 30 are caused by the ad](figures/diag_icons.png)

The ad adds 769 purchases per 100,000 users (95% CI 595–943). It pays for itself if the
contribution profit per incremental purchase is more than about 130 times the incremental cost
per user of showing the ad instead of the PSA (168 times at the lower end of the CI).

### What the experiment does not tell us

![The control group saw a PSA, so the estimate is ad vs. PSA, not ad vs. no ad](figures/diag_baseline.png)

The control group saw a PSA, not nothing, so the estimate is the effect of the ad relative to a
PSA. The data also have no prices or costs, so the break-even ratio above is a threshold, not a
profit estimate.

---

## Repository

| Path | Contents |
|---|---|
| [`demo.py`](demo.py) | quick demo of the headline test |
| [`reproduce.sh`](reproduce.sh) | full replication |
| [`src/`](src) | analysis and build scripts |
| [`Final_Project_Option1_AB_Test.ipynb`](Final_Project_Option1_AB_Test.ipynb) | the analysis as an executed notebook |
| [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper_zh.pdf`](paper/paper_zh.pdf) | paper in English and Chinese, with the full Python code in color in Appendix A (LaTeX sources alongside) |
| [`slides/AB_Test_Presentation_Diagrams.pdf`](slides/AB_Test_Presentation_Diagrams.pdf) | slides (PPTX with speaker notes alongside) |
| [`figures/`](figures) | all figures and diagrams |
| [`results/`](results) | every reported number and all tables |
| [`data/marketing_AB.csv`](data/marketing_AB.csv) | the data |

**Data:** Favio Vázquez (2021), *Marketing A/B Testing*, Kaggle,
<https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing>.
