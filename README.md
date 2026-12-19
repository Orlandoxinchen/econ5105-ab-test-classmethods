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
