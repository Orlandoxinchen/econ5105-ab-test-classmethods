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
