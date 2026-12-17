# %% [markdown]
# # ECON 5105 Final Project - Option 1: Marketing A/B Test
# **Xinchen Leng**
#
# **Question.** Did showing an advertisement (versus a public service announcement, PSA)
# raise the probability that a user converts? Is the difference statistically and
# economically meaningful?
#
# **Data.** Favio Vázquez, *Marketing A/B Testing*, Kaggle
# (https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing). One row per user.
#
# **Methods.** Only tools from the course (Homework 3-5):
# two-proportion $z$-test with the pooled proportion (HW5 Q3), $\chi^2$ test,
# 95% CI with the unpooled standard error, a Monte Carlo simulation of the test under
# $H_0$ (HW3/HW4, `np.random.seed(42)`), the sample-size / power formula (HW4 Q3) and the
# closed-form power $1-\Phi(z_\alpha-\delta)$ (HW4 Part 2), Welch's $t$-test (HW5 Q2),
# OLS with `statsmodels` and HC1 robust standard errors (HW5 Part 2), and a Bonferroni
# correction for the subgroup tests.
#
# Run from the project root: every number in the paper and slides is written by this
# notebook to `results/` and every figure to `figures/`.

# %%
import json, os, pathlib
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(os.environ.get("PROJECT_ROOT", pathlib.Path.cwd()))
if not (ROOT / "data").exists():
    ROOT = ROOT.parent
DATA = ROOT / "data" / "marketing_AB.csv"
FIG = ROOT / "figures"; RES = ROOT / "results"; TAB = RES / "tables"
for p in (FIG, RES, TAB):
    p.mkdir(parents=True, exist_ok=True)

np.random.seed(42)          # same seed as in the homework simulations
ALPHA = 0.05
Z_CRIT = 1.96               # z_{0.025}, two-sided 5% test
Z_POWER = 0.84              # z_{0.20}, 80% power (value used in HW4 Q3)
R = {}                      # every reported number goes in here

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "black", "axes.linewidth": 0.8, "savefig.dpi": 300,
    "savefig.bbox": "tight", "legend.frameon": False,
})
DARK, LIGHT = "black", "0.6"

def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")
    plt.close(fig)

def wald_ci(x, n):
    """p-hat +/- 1.96 * sqrt(p(1-p)/n) for a single proportion."""
    p = x / n
    se = np.sqrt(p * (1 - p) / n)
    return p - Z_CRIT * se, p + Z_CRIT * se

def two_prop_z(x1, n1, x0, n0):
    """Two-proportion z-test exactly as in HW5 Q3: pooled p-hat under H0."""
    p1, p0 = x1 / n1, x0 / n0
    pbar = (x1 + x0) / (n1 + n0)
    se_pool = np.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se_pool
    p_two = 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(p1=p1, p0=p0, pbar=pbar, se_pool=se_pool, z=z, p_two=p_two,
                p_one=1 - stats.norm.cdf(z))

# %% [markdown]
# ## 1. Load and clean

# %%
raw = pd.read_csv(DATA)
df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")]).rename(columns={
    "user id": "user_id", "test group": "group", "converted": "converted",
    "total ads": "total_ads", "most ads day": "day", "most ads hour": "hour"})
df["converted"] = df["converted"].astype(int)
df["treat"] = (df["group"] == "ad").astype(int)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
df["day"] = pd.Categorical(df["day"], DAYS, ordered=True)

R["n_missing_cells"] = int(df.isna().sum().sum())
R["n_dup_users"] = int(df["user_id"].duplicated().sum())
assert R["n_dup_users"] == 0 and R["n_missing_cells"] == 0
R["n"] = len(df)
df.head()

# %% [markdown]
# ## 2. Descriptive statistics by arm

# %%
n1, n0 = int((df.treat == 1).sum()), int((df.treat == 0).sum())
x1, x0 = int(df.loc[df.treat == 1, "converted"].sum()), int(df.loc[df.treat == 0, "converted"].sum())
p1, p0 = x1 / n1, x0 / n0
a_ads, p_ads = df.loc[df.treat == 1, "total_ads"], df.loc[df.treat == 0, "total_ads"]
R.update(n_ad=n1, n_psa=n0, x_ad=x1, x_psa=x0, p_ad=p1, p_psa=p0,
         share_ad=n1 / (n1 + n0), share_psa=n0 / (n1 + n0),
         ads_mean_ad=float(a_ads.mean()), ads_mean_psa=float(p_ads.mean()),
         ads_sd_ad=float(a_ads.std()), ads_sd_psa=float(p_ads.std()),
         ads_median_ad=float(a_ads.median()), ads_median_psa=float(p_ads.median()))
R["p_ad_lo"], R["p_ad_hi"] = wald_ci(x1, n1)
R["p_psa_lo"], R["p_psa_hi"] = wald_ci(x0, n0)
print(R)

# %% [markdown]
# ## 3. Balance checks
#
# The split is roughly 96/4; the intended ratio is not documented. The only covariates
# (`total ads`, `most ads day`, `most ads hour`) are recorded **during** the campaign,
# so they are diagnostics, not pre-treatment characteristics.
#
# * `total ads`: Welch's $t$-test (unequal variances, unequal $n$, HW5 Q2).
# * day and hour of peak exposure: $\chi^2$ test of independence.

# %%
welch = stats.ttest_ind(a_ads, p_ads, equal_var=False)
v1, v0 = a_ads.var() / n1, p_ads.var() / n0
welch_se = np.sqrt(v1 + v0)
welch_df = (v1 + v0) ** 2 / (v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1))
R.update(bal_ads_t=float(welch.statistic), bal_ads_p=float(welch.pvalue),
         bal_ads_se=float(welch_se), bal_ads_df=float(welch_df),
         bal_ads_sdratio=float(max(a_ads.std(), p_ads.std()) / min(a_ads.std(), p_ads.std())))

def chi_indep(col):
    tab = pd.crosstab(df[col], df["group"])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    return tab, chi2, p, dof

tab_day, chi_d, p_d, dof_d = chi_indep("day")
tab_hour, chi_h, p_h, dof_h = chi_indep("hour")
share_day = (tab_day / tab_day.sum()).loc[DAYS]
gap_day = (share_day["ad"] - share_day["psa"]) * 100   # percentage points
R.update(bal_day_chi2=chi_d, bal_day_p=p_d, bal_day_dof=dof_d,
         bal_hour_chi2=chi_h, bal_hour_p=p_h, bal_hour_dof=dof_h,
         bal_day_maxgap=float(gap_day.abs().max()), bal_day_maxgap_day=gap_day.abs().idxmax())
R["share_maxday_ad"] = float(share_day.loc[R["bal_day_maxgap_day"], "ad"])
R["share_maxday_psa"] = float(share_day.loc[R["bal_day_maxgap_day"], "psa"])
print(welch, welch_df); print(share_day.round(4)); print(gap_day.round(2))

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.2))
xs = np.arange(7); w = 0.38
ax.bar(xs - w/2, share_day["ad"] * 100, w, color=DARK, label=f"Ad (n = {n1:,})")
ax.bar(xs + w/2, share_day["psa"] * 100, w, color="white", edgecolor=DARK, hatch="///", label=f"PSA (n = {n0:,})")
ax.set_xticks(xs, [d[:3] for d in DAYS]); ax.set_ylabel("Share of arm (%)")
ax.set_title("Day on which each user saw the most ads, by arm", loc="left", fontsize=11)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.set_ylim(0, 19)
save(fig, "fig3_balance_day")

# %% [markdown]
# ## 4. Primary analysis: two-proportion $z$-test (HW5 Q3)
#
# $H_0: p_{ad} = p_{psa}$ vs. $H_1: p_{ad} \ne p_{psa}$, $\alpha = 0.05$.
# Under $H_0$ both arms share one conversion rate, so the standard error uses the pooled
# proportion $\hat p = (x_{ad}+x_{psa})/(n_{ad}+n_{psa})$. The confidence interval does not
# assume $H_0$, so it uses the unpooled standard error.

# %%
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
# hand-calculation pieces for the paper (same steps as HW5 Q3)
R.update(var_ad=p1 * (1 - p1) / n1, var_psa=p0 * (1 - p0) / n0,
         inv_n_sum=1 / n1 + 1 / n0)
print(f"p_ad = {p1:.5f}, p_psa = {p0:.5f}, pooled = {T['pbar']:.5f}")
print(f"SE_pool = {T['se_pool']:.6f}, z = {T['z']:.3f}, two-sided p = {T['p_two']:.2e}")
print(f"chi2 = {chi2_nc:.3f} (z^2 = {T['z']**2:.3f})")
print(f"diff = {diff:.5f}, SE = {se_unpooled:.6f}, 95% CI [{ci[0]:.5f}, {ci[1]:.5f}]")
print(f"relative lift = {diff/p0:.4f}")

# %% [markdown]
# ### 4b. Simulation check (HW3 / HW4 style)
#
# Simulate 10,000 experiments **under $H_0$** with the same arm sizes: each user converts
# with the pooled probability $\hat p$. For each simulated experiment compute the same
# $z$ statistic. Two questions: (i) does the test reject about 5% of the time when $H_0$
# is true? (ii) how often is $|z|$ at least as large as the observed value?

# %%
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
print({k: R[k] for k in ["sim_type1", "sim_type1_mcse", "sim_n_extreme", "sim_max_absz", "sim_p"]})

# %%
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
lab = ["PSA\n(control)", "Ad\n(treatment)"]; ps = np.array([p0, p1])
los = np.array([R["p_psa_lo"], R["p_ad_lo"]]); his = np.array([R["p_psa_hi"], R["p_ad_hi"]])
ax[0].bar([0, 1], ps * 100, 0.55, color=["white", DARK], edgecolor=DARK, hatch=["///", ""])
ax[0].errorbar([0, 1], ps * 100, yerr=[(ps - los) * 100, (his - ps) * 100],
               fmt="none", ecolor="0.4", capsize=5, lw=1.2)
for i in range(2):
    ax[0].text(i, his[i] * 100 + 0.08, f"{ps[i]*100:.2f}%", ha="center", fontsize=10)
ax[0].set_xticks([0, 1], lab); ax[0].set_ylabel("Conversion rate (%)"); ax[0].set_ylim(0, 3.1)
ax[0].set_title("(a) Conversion by arm, 95% CI", loc="left", fontsize=10)

ax[1].hist(sim_z, bins=np.linspace(-4.5, 4.5, 31), color=LIGHT, density=True, label=f"Simulated $z$ under H$_0$ ({N_SIM:,} reps)")
zz = np.linspace(-4.5, 4.5, 300)
ax[1].plot(zz, stats.norm.pdf(zz), color=DARK, lw=1, label="N(0, 1)")
for c in (-Z_CRIT, Z_CRIT):
    ax[1].axvline(c, color=DARK, lw=0.8, ls=":")
ax[1].annotate(f"observed\nz = {T['z']:.2f}", xy=(T["z"], 0), xytext=(T["z"] - 0.4, 0.28),
               ha="right", fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].axvline(T["z"], color=DARK, lw=1.8, zorder=5)
ax[1].set_xlim(-4.5, 8.2); ax[1].set_yticks([]); ax[1].set_xlabel("$z$ statistic")
ax[1].set_title("(b) Observed z vs. its null distribution", loc="left", fontsize=10)
ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=1.2)
fig.tight_layout()
save(fig, "fig1_primary")

# %% [markdown]
# ## 5. Power and sample size (HW4)
#
# **Sample size, equal groups (HW4 Q3).**
# $n = (z_\alpha + z_\beta)^2\,[p_0(1-p_0) + p_1(1-p_1)]/(p_1-p_0)^2$ per group, here with
# $z_{0.025} = 1.96$ (two-sided) and $z_{0.20} = 0.84$.
#
# **Power of the realized design (HW4 Part 2).** With standardized distance
# $\delta = \Delta / SE(\hat\Delta)$, power $\approx 1 - \Phi(1.96 - \delta)$.
# The minimum detectable effect (MDE) solves $\delta = 1.96 + 0.84 = 2.80$.

# %%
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
R["n_req_num"] = num
R["zsum_sq"] = (Z_CRIT + Z_POWER) ** 2
R["var_term"] = p0 * (1 - p0) + p1 * (1 - p1)
# SE of the realized split vs a 50/50 split of the same total sample (same rates)
v_now = p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0
v_eq = p1 * (1 - p1) / n_half + p0 * (1 - p0) / n_half
R["se_5050"] = float(np.sqrt(v_eq)); R["var_ratio_5050"] = float(v_now / v_eq)

# simulated power at three true lifts (check on the closed form, as in HW4 Part 2)
sim_pow = []
for d_true in [0.001, 0.002, float(R["mde"]), 0.003]:
    xa = np.random.binomial(n1, p0 + d_true, size=N_SIM); xp = np.random.binomial(n0, p0, size=N_SIM)
    pa, pp_ = xa / n1, xp / n0; pb = (xa + xp) / (n1 + n0)
    zs = (pa - pp_) / np.sqrt(pb * (1 - pb) * (1 / n1 + 1 / n0))
    sim_pow.append(dict(delta=d_true, sim=float(np.mean(np.abs(zs) > Z_CRIT)), theory=float(power(d_true, n1, n0))))
R["sim_power"] = sim_pow
print({k: R[k] for k in ["mde", "mde_rel", "mde_5050", "power_obs", "delta_obs", "n_req_equal", "var_ratio_5050"]})
print(sim_pow)

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.3))
deltas = np.linspace(0, 0.009, 300)
ax.plot(deltas * 100, [power(d, n1, n0) for d in deltas], "-", color=DARK, lw=1.4,
        label=f"Realized {R['share_ad']*100:.0f}/{R['share_psa']*100:.0f} split")
ax.plot(deltas * 100, [power(d, n_half, n_half) for d in deltas], "--", color=DARK, lw=1.4,
        label="50/50 split, same total N")
ax.plot([s["delta"] * 100 for s in sim_pow], [s["sim"] for s in sim_pow], "o", mfc="white", mec=DARK, ms=6,
        label=f"Simulated ({N_SIM:,} reps)")
ax.axhline(0.8, color=LIGHT, lw=0.8); ax.text(0.62, 0.82, "power = 0.80", color="0.35", fontsize=9)
ax.axvline(diff * 100, color=DARK, lw=0.8, ls=":")
ax.text(diff * 100 - 0.01, 0.62, f"observed\nlift = {diff*100:.2f} pp", fontsize=9, ha="right")
ax.set_xlabel("True absolute lift (percentage points)"); ax.set_ylabel("Power (two-sided, \u03b1 = 0.05)")
ax.set_title(f"Power of the design (baseline = PSA rate {p0*100:.2f}%)", loc="left", fontsize=11)
ax.legend(loc="lower left", bbox_to_anchor=(0.38, 0.04), fontsize=9); ax.set_ylim(0, 1.02); ax.set_xlim(0, 0.9)
save(fig, "fig5_power")

# %% [markdown]
# ## 6. Economic significance
#
# No prices or costs are in the data, so the effect is expressed per 100,000 users and as a
# break-even condition. All of these are linear in $\Delta$, so their 95% intervals are the
# CI for $\Delta$ multiplied through.

# %%
R["incr_per_100k"] = diff * 100_000
R["incr_per_100k_lo"], R["incr_per_100k_hi"] = ci[0] * 100_000, ci[1] * 100_000
R["incr_conv_ad_arm"] = diff * n1
R["incr_conv_ad_arm_lo"], R["incr_conv_ad_arm_hi"] = ci[0] * n1, ci[1] * n1
R["attrib_share"] = diff * n1 / x1
R["attrib_share_lo"], R["attrib_share_hi"] = ci[0] * n1 / x1, ci[1] * n1 / x1
R["breakeven_multiplier"] = 1 / diff
R["breakeven_multiplier_conservative"] = 1 / ci[0]
print({k: round(R[k], 4) for k in ["incr_per_100k", "attrib_share", "incr_conv_ad_arm", "breakeven_multiplier", "breakeven_multiplier_conservative"]})

# %% [markdown]
# ## 7. Robustness: OLS with `statsmodels` (HW5 Part 2)
#
# Linear probability model $Y_i = \beta_0 + \beta_1\,\text{Ad}_i + \text{FE} + u_i$, HC1 robust
# standard errors (a binary outcome has variance $p(1-p)$, which differs by arm).
# With no controls, $\hat\beta_1$ is exactly $\hat p_{ad} - \hat p_{psa}$.
# Column (4) adds $\log(\text{total ads})$, a post-treatment variable, as a sensitivity check only.
# Alternative sample: drop the top 1% of users by total ads.

# %%
specs = {
    "(1) No controls": "converted ~ treat",
    "(2) + day FE": "converted ~ treat + C(day)",
    "(3) + day, hour FE": "converted ~ treat + C(day) + C(hour)",
    "(4) + log total ads": "converted ~ treat + C(day) + C(hour) + np.log(total_ads)",
}
lpm = {k: smf.ols(f, data=df).fit(cov_type="HC1") for k, f in specs.items()}
R["lpm"] = {k: dict(b=float(m.params["treat"]), se=float(m.bse["treat"]),
                    lo=float(m.conf_int().loc["treat", 0]), hi=float(m.conf_int().loc["treat", 1]),
                    t=float(m.tvalues["treat"]), p=float(m.pvalues["treat"]), r2=float(m.rsquared),
                    n=int(m.nobs)) for k, m in lpm.items()}
assert np.isclose(R["lpm"]["(1) No controls"]["b"], diff)
m_plain = smf.ols("converted ~ treat", data=df).fit()
R["lpm_plain_se"] = float(m_plain.bse["treat"])
for k, v in R["lpm"].items():
    print(f"{k:24s} b = {v['b']:.5f}  se = {v['se']:.5f}  R2 = {v['r2']:.4f}")

cut = df["total_ads"].quantile(0.99)
trim = df[df.total_ads <= cut]
mt = smf.ols("converted ~ treat", data=trim).fit(cov_type="HC1")
R.update(trim_cut=float(cut), trim_n=int(len(trim)), trim_dropped=int(len(df) - len(trim)),
         trim_b=float(mt.params["treat"]), trim_se=float(mt.bse["treat"]),
         trim_lo=float(mt.conf_int().loc["treat", 0]), trim_hi=float(mt.conf_int().loc["treat", 1]))
print({k: R[k] for k in ["trim_cut", "trim_n", "trim_b", "trim_lo", "trim_hi"]})

# %% [markdown]
# ## 8. Heterogeneity (exploratory) with a Bonferroni correction
#
# The same two-proportion $z$-test within 7 day-of-week groups and 4 time-of-day blocks.
# To keep the chance of any false "win" at 5% within each family, each test uses
# $\alpha/m$ (Bonferroni): $0.05/7$ for days, $0.05/4$ for blocks; equivalently
# the Bonferroni-adjusted $p$-value is $\min(1, m\cdot p)$.

# %%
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

het_day, zb_day = subgroup("day", DAYS)
df["block"] = pd.cut(df.hour, [-1, 5, 11, 17, 23], labels=["Night 0-5", "Morning 6-11", "Afternoon 12-17", "Evening 18-23"])
BLOCKS = list(df.block.cat.categories)
het_blk, zb_blk = subgroup("block", BLOCKS)
R["het_day"] = het_day.to_dict(orient="records"); R["het_blk"] = het_blk.to_dict(orient="records")
R.update(zb_day=float(zb_day), zb_blk=float(zb_blk),
         het_day_n_sig_raw=int((het_day.p < ALPHA).sum()), het_day_n_sig_bonf=int((het_day.p_bonf < ALPHA).sum()),
         het_blk_n_sig_raw=int((het_blk.p < ALPHA).sum()), het_blk_n_sig_bonf=int((het_blk.p_bonf < ALPHA).sum()))
R["het_day_max"] = het_day.loc[het_day["diff"].idxmax(), ["level", "diff"]].to_dict()
R["het_day_min"] = het_day.loc[het_day["diff"].idxmin(), ["level", "diff"]].to_dict()
R["het_day_sig_bonf_levels"] = het_day.loc[het_day.p_bonf < ALPHA, "level"].tolist()
print(het_day.round(5)); print(het_blk.round(5))

# %% [markdown]
# The night block has very few PSA conversions, so the normal approximation behind the
# $z$-test is weak there. Check it the same way as in Section 4b: simulate 10,000 night-block
# experiments under $H_0$ (pooled night conversion rate) and count how often the simulated
# $|z|$ reaches the observed one.

# %%
nb = het_blk.set_index("level").loc["Night 0-5"]
pb_n = (nb.x_ad + nb.x_psa) / (nb.n_ad + nb.n_psa)
sxa = np.random.binomial(int(nb.n_ad), pb_n, size=N_SIM); sxp = np.random.binomial(int(nb.n_psa), pb_n, size=N_SIM)
spb = (sxa + sxp) / (nb.n_ad + nb.n_psa)
with np.errstate(divide="ignore", invalid="ignore"):
    sz = (sxa / nb.n_ad - sxp / nb.n_psa) / np.sqrt(spb * (1 - spb) * (1 / nb.n_ad + 1 / nb.n_psa))
R["night"] = dict(n_ad=int(nb.n_ad), n_psa=int(nb.n_psa), x_ad=int(nb.x_ad), x_psa=int(nb.x_psa),
                  z=float(nb.z), p=float(nb.p), exp_psa=float(nb.exp_psa),
                  sim_extreme=int(np.sum(np.abs(sz) >= abs(nb.z))),
                  sim_p=float(np.mean(np.abs(sz) >= abs(nb.z))))
print(R["night"])

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.3))
rows = [("Overall", diff, ci[0], ci[1], ci[0], ci[1])]
rows += [(r.level, r["diff"], r.lo, r.hi, r.lo_bonf, r.hi_bonf) for _, r in het_day.iterrows()]
rows += [(r.level, r["diff"], r.lo, r.hi, r.lo_bonf, r.hi_bonf) for _, r in het_blk.iterrows()]
ys = np.arange(len(rows))[::-1].astype(float)
ys[1:8] -= 0.5; ys[8:] -= 1.0
for y, (name, d_, lo, hi, los_, his_) in zip(ys, rows):
    ax.plot([los_ * 100, his_ * 100], [y, y], color=LIGHT, lw=1.0)
    ax.plot([lo * 100, hi * 100], [y, y], color=DARK, lw=2.2)
    ax.plot(d_ * 100, y, "s" if name == "Overall" else "o", color=DARK if name == "Overall" else "white", mec=DARK, ms=6)
ax.set_yticks(ys, [r[0] for r in rows]); ax.axvline(0, color=DARK, lw=0.6)
ax.axvline(diff * 100, color=DARK, lw=0.6, ls=":")
ax.set_xlabel("Ad $-$ PSA conversion (percentage points)")
ax.set_title("Lift by day of most ads and by time of day", loc="left", fontsize=11)
ax.text(1.02, 0.02, "thick: 95% CI\nthin: Bonferroni\n95% CI", transform=ax.transAxes, fontsize=8, va="bottom")
save(fig, "fig4_heterogeneity")

# %%
# Conversion by hour of most ads, by arm (descriptive), 95% CI p +/- 1.96 SE
hr = df.groupby(["hour", "group"])["converted"].agg(["sum", "size"]).unstack("group")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for grp, mk, fc in [("ad", "o", DARK), ("psa", "s", "white")]:
    xx, nn = hr[("sum", grp)].to_numpy(), hr[("size", grp)].to_numpy()
    lo_, hi_ = wald_ci(xx, nn)
    if grp == "psa":
        ax.fill_between(hr.index, np.clip(lo_, 0, None) * 100, hi_ * 100, color="0.88", lw=0, label="PSA 95% CI")
    ax.plot(hr.index, xx / nn * 100, mk + "-", color=DARK, mfc=fc, ms=4, lw=1, label="Ad" if grp == "ad" else "PSA")
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day on which the user saw the most ads")
ax.set_ylabel("Conversion rate (%)"); ax.set_title("Conversion by hour of peak exposure", loc="left", fontsize=11)
ax.set_ylim(0, 5)
small = hr.index[hr[("size", "psa")] < 300]
ax.text(0.01, 0.97, f"PSA arm has < 300 users in hours {small.min()}-{small.max()}; CI band clipped at 5%",
        transform=ax.transAxes, fontsize=8, va="top", color="0.3")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
R["n_hours_ad_above_psa"] = int((hr[("sum", "ad")] / hr[("size", "ad")] > hr[("sum", "psa")] / hr[("size", "psa")]).sum())
save(fig, "fig2_hour")

# %%
# Descriptive exposure gradient: conversion by total-ads bin and arm (NOT causal)
bins = [0, 5, 10, 20, 50, 100, 200, np.inf]
labels = ["1-5", "6-10", "11-20", "21-50", "51-100", "101-200", ">200"]
df["ads_bin"] = pd.cut(df.total_ads, bins, labels=labels)
dose = df.groupby(["ads_bin", "group"], observed=True)["converted"].agg(["mean", "size", "sum"]).unstack("group")
R["dose"] = {lb: dict(p_ad=float(dose.loc[lb, ("mean", "ad")]), p_psa=float(dose.loc[lb, ("mean", "psa")]),
                      n_ad=int(dose.loc[lb, ("size", "ad")]), n_psa=int(dose.loc[lb, ("size", "psa")])) for lb in labels}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
xs = np.arange(len(labels))
for grp, mk, fc in [("ad", "o", DARK), ("psa", "s", "white")]:
    pp = dose[("mean", grp)].to_numpy(); nn = dose[("size", grp)].to_numpy(); xx = dose[("sum", grp)].to_numpy()
    lo_, hi_ = wald_ci(xx, nn); lo_ = np.clip(lo_, 0, None)
    ax.errorbar(xs + (0.08 if grp == "ad" else -0.08), pp * 100, yerr=[(pp - lo_) * 100, (hi_ - pp) * 100],
                fmt=mk + "-", color=DARK, mfc=fc, capsize=3, lw=1, ms=5, label="Ad" if grp == "ad" else "PSA")
ax.set_xticks(xs, labels); ax.set_xlabel("Total ads seen during campaign"); ax.set_ylabel("Conversion rate (%)")
ax.set_title("Conversion rises with exposure in both arms (descriptive, not causal)", loc="left", fontsize=11)
ax.legend(loc="upper left")
save(fig, "fig6_dose")

# %% [markdown]
# ## 9. Export numbers and tables for the paper and slides

# %%
def to_py(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    return o
(RES / "results.json").write_text(json.dumps(to_py(R), indent=2))

def pct(v, d=2): return f"{v*100:.{d}f}"
def comma(v): return f"{int(round(v)):,}"
def sci(v, d=1):
    m, e = f"{v:.{d}e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"
def pfmt(p):
    if p == 0: return "$<10^{-15}$"
    if p < 1e-4: return f"${sci(p)}$"
    return f"{p:.3f}" if p >= 0.01 else f"{p:.4f}"

nt = R["night"]
M = {
    "N": comma(R["n"]), "NAd": comma(n1), "NPsa": comma(n0), "XAd": comma(x1), "XPsa": comma(x0),
    "XTot": comma(x1 + x0), "NTot": comma(n1 + n0),
    "ShareAd": pct(R["share_ad"], 1), "SharePsa": pct(R["share_psa"], 1),
    "PAd": pct(p1, 3), "PPsa": pct(p0, 3), "PAdShort": pct(p1, 2), "PPsaShort": pct(p0, 2),
    "PAdDec": f"{p1:.5f}", "PPsaDec": f"{p0:.5f}", "PBarDec": f"{T['pbar']:.5f}",
    "PAdLo": pct(R["p_ad_lo"], 3), "PAdHi": pct(R["p_ad_hi"], 3), "PPsaLo": pct(R["p_psa_lo"], 3), "PPsaHi": pct(R["p_psa_hi"], 3),
    "InvNSum": f"{R['inv_n_sum']:.7f}", "SePoolDec": f"{T['se_pool']:.6f}",
    "DiffDec": f"{diff:.5f}", "SeDiffDec": f"{se_unpooled:.6f}",
    "VarAdDec": sci(R["var_ad"], 3), "VarPsaDec": sci(R["var_psa"], 3),
    "Diff": pct(diff, 3), "DiffShort": pct(diff, 2), "SeDiff": pct(se_unpooled, 3), "SePool": pct(T["se_pool"], 3),
    "CiLo": pct(ci[0], 3), "CiHi": pct(ci[1], 3), "CiLoDec": f"{ci[0]:.5f}", "CiHiDec": f"{ci[1]:.5f}",
    "Lift": pct(R["lift"], 1), "RR": f"{R['rr']:.3f}",
    "Z": f"{T['z']:.2f}", "ZSq": f"{T['z']**2:.2f}", "PZ": pfmt(T["p_two"]), "PZOne": pfmt(T["p_one"]),
    "ChiSq": f"{chi2_nc:.2f}", "MinExp": comma(R["min_expected"]),
    "SimN": comma(N_SIM), "SimTypeOne": f"{R['sim_type1']:.4f}", "SimMcse": f"{R['sim_type1_mcse']:.4f}",
    "SimExtreme": str(R["sim_n_extreme"]), "SimMaxZ": f"{R['sim_max_absz']:.2f}", "SimP": f"{R['sim_p']:.6f}",
    "MDE": pct(R["mde"], 2), "MDERel": pct(R["mde_rel"], 1), "MDEEq": pct(R["mde_5050"], 2), "MDEEqRel": pct(R["mde_5050_rel"], 1),
    "PowerObs": pct(R["power_obs"], 1) if R["power_obs"] < 0.9995 else "$>99.9$",
    "DeltaObs": f"{R['delta_obs']:.2f}",
    "ZSumSq": f"{R['zsum_sq']:.2f}", "VarTerm": f"{R['var_term']:.5f}", "NReqEq": comma(np.ceil(R["n_req_equal"])),
    "NReqEqRaw": f"{R['n_req_equal']:,.1f}",
    "VarRatio": f"{R['var_ratio_5050']:.1f}", "SeEq": pct(R["se_5050"], 3),
    "IncrPerHundredK": comma(R["incr_per_100k"]), "IncrPerHundredKLo": comma(R["incr_per_100k_lo"]),
    "IncrPerHundredKHi": comma(R["incr_per_100k_hi"]),
    "AttribShare": pct(R["attrib_share"], 0), "AttribLo": pct(R["attrib_share_lo"], 0), "AttribHi": pct(R["attrib_share_hi"], 0),
    "IncrConv": comma(R["incr_conv_ad_arm"]), "IncrConvLo": comma(R["incr_conv_ad_arm_lo"]), "IncrConvHi": comma(R["incr_conv_ad_arm_hi"]),
    "BreakEven": f"{R['breakeven_multiplier']:.0f}", "BreakEvenCons": f"{R['breakeven_multiplier_conservative']:.0f}",
    "AdsMeanAd": f"{R['ads_mean_ad']:.2f}", "AdsMeanPsa": f"{R['ads_mean_psa']:.2f}",
    "AdsSdAd": f"{R['ads_sd_ad']:.2f}", "AdsSdPsa": f"{R['ads_sd_psa']:.2f}",
    "AdsMedAd": f"{R['ads_median_ad']:.0f}", "AdsMedPsa": f"{R['ads_median_psa']:.0f}",
    "BalAdsT": f"{R['bal_ads_t']:.2f}", "BalAdsP": f"{R['bal_ads_p']:.2f}", "BalAdsDf": comma(R["bal_ads_df"]),
    "BalAdsSe": f"{R['bal_ads_se']:.3f}", "BalAdsSdRatio": f"{R['bal_ads_sdratio']:.2f}",
    "BalDayChi": f"{chi_d:.1f}", "BalDayDf": str(dof_d), "BalDayP": pfmt(p_d),
    "BalHourChi": f"{chi_h:.1f}", "BalHourDf": str(dof_h), "BalHourP": pfmt(p_h),
    "BalDayMaxGap": f"{R['bal_day_maxgap']:.1f}", "BalDayMaxGapDay": R["bal_day_maxgap_day"],
    "ShareMaxDayAd": pct(R["share_maxday_ad"], 1), "ShareMaxDayPsa": pct(R["share_maxday_psa"], 1),
    "TrimCut": f"{cut:.0f}", "TrimN": comma(R["trim_n"]), "TrimDropped": comma(R["trim_dropped"]),
    "TrimB": pct(R["trim_b"], 3), "TrimLo": pct(R["trim_lo"], 3), "TrimHi": pct(R["trim_hi"], 3),
    "LpmPlainSe": pct(R["lpm_plain_se"], 3),
    "HetDaySigRaw": str(R["het_day_n_sig_raw"]), "HetDaySigBonf": str(R["het_day_n_sig_bonf"]),
    "HetBlkSigRaw": str(R["het_blk_n_sig_raw"]), "HetBlkSigBonf": str(R["het_blk_n_sig_bonf"]),
    "ZbDay": f"{zb_day:.2f}", "ZbBlk": f"{zb_blk:.2f}",
    "AlphaDay": f"{ALPHA/7:.4f}", "AlphaBlk": f"{ALPHA/4:.4f}",
    "HoursAdAbove": str(R["n_hours_ad_above_psa"]),
    "HetDayMaxDay": R["het_day_max"]["level"], "HetDayMax": pct(R["het_day_max"]["diff"], 2),
    "HetDayMinDay": R["het_day_min"]["level"], "HetDayMin": pct(R["het_day_min"]["diff"], 2),
    "NightNAd": comma(nt["n_ad"]), "NightNPsa": comma(nt["n_psa"]), "NightXAd": comma(nt["x_ad"]), "NightXPsa": comma(nt["x_psa"]),
    "NightZ": f"{nt['z']:.2f}", "NightP": pfmt(nt["p"]), "NightExp": f"{nt['exp_psa']:.1f}",
    "NightSimExtreme": str(nt["sim_extreme"]), "NightSimP": f"{nt['sim_p']:.4f}",
}
for i, s in enumerate(R["sim_power"]):
    M[f"SimPow{'ABCD'[i]}"] = f"{s['sim']:.3f}"; M[f"ThPow{'ABCD'[i]}"] = f"{s['theory']:.3f}"
for k, v in R["lpm"].items():
    tag = "ABCD"["(1)(2)(3)(4)".index(k[:3]) // 3]
    M[f"Lpm{tag}"] = pct(v["b"], 3); M[f"Lpm{tag}Se"] = pct(v["se"], 3)
for lb, tag in zip(labels, ["One", "Two", "Three", "Four", "Five", "Six", "Seven"]):
    M[f"DoseAd{tag}"] = pct(R["dose"][lb]["p_ad"], 2); M[f"DosePsa{tag}"] = pct(R["dose"][lb]["p_psa"], 2)
(RES / "numbers.tex").write_text("".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in M.items()))
(RES / "numbers.json").write_text(json.dumps(M, indent=2, ensure_ascii=False))

# --- LaTeX tables ---
def row(*cells): return " & ".join(cells) + r" \\" + "\n"
t = r"\begin{tabular}{lrr}" + "\n" + r"\toprule" + "\n" + row("", "Ad (treatment)", "PSA (control)") + r"\midrule" + "\n"
t += row("Users", comma(n1), comma(n0))
t += row("Share of sample (\\%)", pct(R["share_ad"], 1), pct(R["share_psa"], 1))
t += row("Conversions", comma(x1), comma(x0))
t += row("Conversion rate (\\%)", pct(p1, 3), pct(p0, 3))
t += row("Total ads seen: mean", f"{a_ads.mean():.2f}", f"{p_ads.mean():.2f}")
t += row("Total ads seen: s.d.", f"{a_ads.std():.2f}", f"{p_ads.std():.2f}")
t += row("Total ads seen: median", f"{a_ads.median():.0f}", f"{p_ads.median():.0f}")
t += row("Total ads seen: max", comma(a_ads.max()), comma(p_ads.max()))
t += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
(TAB / "tab1_descriptives.tex").write_text(t)

t = r"\begin{tabular}{lrl}" + "\n" + r"\toprule" + "\n" + row("Quantity", "Estimate", "95\\% CI") + r"\midrule" + "\n"
t += row("Conversion rate, ad (\\%)", pct(p1, 3), f"[{pct(R['p_ad_lo'],3)}, {pct(R['p_ad_hi'],3)}]")
t += row("Conversion rate, PSA (\\%)", pct(p0, 3), f"[{pct(R['p_psa_lo'],3)}, {pct(R['p_psa_hi'],3)}]")
t += row("Pooled conversion rate $\\hat p$ (\\%)", pct(T["pbar"], 3), "")
t += row("Absolute lift $\\hat p_{ad}-\\hat p_{psa}$ (pp)", pct(diff, 3), f"[{pct(ci[0],3)}, {pct(ci[1],3)}]")
t += row("Relative lift $\\hat\\Delta/\\hat p_{psa}$ (\\%)", pct(R["lift"], 1), "")
t += r"\midrule" + "\n"
t += row("Pooled SE (test), pp", pct(T["se_pool"], 3), "")
t += row("Unpooled SE (CI), pp", pct(se_unpooled, 3), "")
t += row("$z$ statistic", f"{T['z']:.2f}", "")
t += row("Two-sided $p$-value", pfmt(T["p_two"]), "")
t += row("$\\chi^2(1)$ (no continuity correction)", f"{chi2_nc:.2f}", "")
t += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
(TAB / "tab2_primary.tex").write_text(t)

t = r"\begin{tabular}{lrrrr}" + "\n" + r"\toprule" + "\n" + row("", "(1)", "(2)", "(3)", "(4)") + r"\midrule" + "\n"
L = list(R["lpm"].values())
t += row("Ad (vs.\\ PSA)", *[f"{v['b']*100:.3f}" for v in L])
t += row("", *[f"({v['se']*100:.3f})" for v in L])
t += row("Day-of-week FE", "", "Yes", "Yes", "Yes")
t += row("Hour-of-day FE", "", "", "Yes", "Yes")
t += row("log(total ads)", "", "", "", "Yes")
t += row("$R^2$", *[f"{v['r2']:.4f}" for v in L])
t += row("Users", *[comma(v["n"]) for v in L])
t += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
(TAB / "tab3_lpm.tex").write_text(t)

t = r"\begin{tabular}{lrrrrrrr}" + "\n" + r"\toprule" + "\n"
t += row("Subgroup", "$n_{ad}$", "$n_{psa}$", "Ad (\\%)", "PSA (\\%)", "Lift (pp)", "$z$", "$p_{Bonf}$") + r"\midrule" + "\n"
for frame in (het_day, het_blk):
    for _, r_ in frame.iterrows():
        t += row(str(r_.level), comma(r_.n_ad), comma(r_.n_psa), pct(r_.p_ad, 2), pct(r_.p_psa, 2),
                 pct(r_["diff"], 2), f"{r_.z:.2f}", pfmt(r_.p_bonf))
    t += r"\midrule" + "\n"
t = t[: -len(r"\midrule" + "\n")] + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
(TAB / "tab5_heterogeneity.tex").write_text(t)
print("wrote", sorted(p.name for p in RES.rglob("*") if p.is_file()))
