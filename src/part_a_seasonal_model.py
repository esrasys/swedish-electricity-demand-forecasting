"""Part A - the MSc method on Swedish electricity demand.

Same steps as the MSc thesis (regional rainfall, Turkey, 1970-2010):
  1. Model monthly averages per region with a full month-means model (12 parameters).
  2. Replace it with a periodic (Fourier) model: mu + sum_k [A_k cos(2*pi*k*m/12) + B_k sin(2*pi*k*m/12)].
  3. Choose the number of harmonics with nested F-tests against the full model and AIC.
  4. Ask which regions share the same seasonal shape (the thesis regrouped provinces with
     discriminant analysis; with 4 zones we test poolability and compare profile distances).

Differences from the thesis, and why:
  - log consumption, so the seasonal effect is a percentage and comparable across zones;
  - year fixed effects, because demand levels shifted (e.g. the 2022-23 energy-price shock),
    so the seasonal shape is estimated relative to each year's own level.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
ZONES = ["SE1", "SE2", "SE3", "SE4"]


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ym"] = df["date"].dt.to_period("M")
    m = (df.groupby(["zone", "ym"])
           .agg(cons=("cons_gwh", "mean"), days=("cons_gwh", "size"))
           .reset_index())
    m = m[m["days"] >= 28]                      # complete months only
    m["month"] = m["ym"].dt.month
    m["year"] = m["ym"].dt.year
    m["logc"] = np.log(m["cons"])
    for k in range(1, 7):
        m[f"c{k}"] = np.cos(2 * np.pi * k * m["month"] / 12)
        m[f"s{k}"] = np.sin(2 * np.pi * k * m["month"] / 12)
    return m


def harmonic_terms(k: int) -> str:
    terms = []
    for j in range(1, k + 1):
        terms.append(f"c{j}")
        if j < 6:                               # sin(pi*m) = 0 for integer m
            terms.append(f"s{j}")
    return " + ".join(terms)


def nested_f(restricted, full):
    df_num = restricted.df_resid - full.df_resid
    f = ((restricted.ssr - full.ssr) / df_num) / (full.ssr / full.df_resid)
    p = 1 - stats.f.cdf(f, df_num, full.df_resid)
    return f, df_num, p


def select_harmonics(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone in ZONES:
        d = m[m["zone"] == zone]
        full = smf.ols("logc ~ C(year) + C(month)", data=d).fit()
        rows.append(dict(zone=zone, model="Month means (full)", params=11, AIC=full.aic,
                         R2=full.rsquared, F_vs_full=np.nan, p_vs_full=np.nan))
        for k in range(1, 6):
            fit = smf.ols(f"logc ~ C(year) + {harmonic_terms(k)}", data=d).fit()
            f, dfn, p = nested_f(fit, full)
            rows.append(dict(zone=zone, model=f"Fourier K={k}", params=2 * k, AIC=fit.aic,
                             R2=fit.rsquared, F_vs_full=f, p_vs_full=p))
    res = pd.DataFrame(rows)
    # thesis rule: the smallest K that the F-test cannot reject against the full model (5%);
    # AIC reported alongside as a second opinion
    chosen = []
    for zone, g in res.groupby("zone"):
        ok = g[(g["model"] != "Month means (full)") & (g["p_vs_full"] > 0.05)]
        k_f = ok["params"].min() // 2 if len(ok) else 6
        k_aic = g.loc[g["AIC"].idxmin(), "model"]
        chosen.append(dict(zone=zone, K_by_F_test=int(k_f), best_by_AIC=k_aic))
    return res, pd.DataFrame(chosen)


def poolability(m: pd.DataFrame, k: int = 3):
    """Do all zones share one seasonal shape? Chow-type F-test (also the PhD's question)."""
    pooled = smf.ols(f"logc ~ C(zone):C(year) + {harmonic_terms(k)}", data=m).fit()
    separate = smf.ols(f"logc ~ C(zone):C(year) + C(zone):({harmonic_terms(k)})", data=m).fit()
    f, dfn, p = nested_f(pooled, separate)
    pairs = []
    for i, a in enumerate(ZONES):
        for b in ZONES[i + 1:]:
            d = m[m["zone"].isin([a, b])]
            r = smf.ols(f"logc ~ C(zone):C(year) + {harmonic_terms(k)}", data=d).fit()
            u = smf.ols(f"logc ~ C(zone):C(year) + C(zone):({harmonic_terms(k)})", data=d).fit()
            fp, _, pp = nested_f(r, u)
            pairs.append(dict(pair=f"{a}-{b}", F=fp, p=pp))
    return dict(F=f, df=dfn, p=p), pd.DataFrame(pairs)


def seasonal_profiles(m: pd.DataFrame) -> pd.DataFrame:
    """Average % deviation from the yearly level, by month (removes level differences)."""
    m = m.copy()
    m["dev"] = m["logc"] - m.groupby(["zone", "year"])["logc"].transform("mean")
    return m.groupby(["zone", "month"])["dev"].mean().unstack(0) * 100


def plots(m, profiles):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for zone in ZONES:
        ax.plot(profiles.index, profiles[zone], marker="o", label=zone)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("% above / below the year's average")
    ax.set_title("Seasonal shape of electricity demand by bidding zone (2017-2026)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "a1_seasonal_profiles.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    dendrogram(linkage(profiles.T.values, method="ward"), labels=list(profiles.columns), ax=ax)
    ax.set_title("Zones grouped by seasonal shape (Ward)")
    ax.set_ylabel("distance")
    fig.tight_layout()
    fig.savefig(FIGS / "a2_zone_dendrogram.png", dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, zone in zip(axes.ravel(), ZONES):
        d = m[m["zone"] == zone]
        fit = smf.ols(f"logc ~ C(year) + {harmonic_terms(3)}", data=d).fit()
        ax.plot(d["ym"].dt.to_timestamp(), d["cons"], lw=1, label="observed")
        ax.plot(d["ym"].dt.to_timestamp(), np.exp(fit.fittedvalues), lw=1, label="Fourier K=3 + year effects")
        ax.set_title(zone)
        ax.set_ylabel("GWh/day")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Monthly average demand: observed vs periodic model")
    fig.tight_layout()
    fig.savefig(FIGS / "a3_fit_monthly.png", dpi=150)


if __name__ == "__main__":
    df = pd.read_csv(PANEL, parse_dates=["date"])
    m = monthly(df)
    res, chosen = select_harmonics(m)
    pool, pairs = poolability(m)
    profiles = seasonal_profiles(m)
    plots(m, profiles)

    res.round(4).to_csv(REPORTS / "a_model_selection.csv", index=False)
    with open(REPORTS / "a_summary.txt", "w") as f:
        f.write("Model selection (log monthly demand, year fixed effects)\n")
        f.write(res.round(3).to_string(index=False) + "\n\n")
        f.write("Chosen number of harmonics\n" + chosen.to_string(index=False) + "\n\n")
        f.write(f"Poolability, all zones share one seasonal shape (K=3): F={pool['F']:.2f}, "
                f"df={pool['df']}, p={pool['p']:.4g}\n")
        f.write("Pairwise poolability\n" + pairs.round(4).to_string(index=False) + "\n\n")
        f.write("Seasonal profile, % vs yearly mean\n" + profiles.round(1).to_string() + "\n")
    print(open(REPORTS / "a_summary.txt").read())
