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
| [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper_zh.pdf`](paper/paper_zh.pdf) | paper in English and Chinese (LaTeX sources alongside) |
| [`slides/AB_Test_Presentation_Diagrams.pdf`](slides/AB_Test_Presentation_Diagrams.pdf) | slides (PPTX with speaker notes alongside) |
| [`figures/`](figures) | all figures and diagrams |
| [`results/`](results) | every reported number and all tables |
| [`data/marketing_AB.csv`](data/marketing_AB.csv) | the data |

**Data:** Favio Vázquez (2021), *Marketing A/B Testing*, Kaggle,
<https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing>.
