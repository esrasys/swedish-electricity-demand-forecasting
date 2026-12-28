"""Part C (blog part 2) - Should the zones learn from each other? Pooled panel models.

Part A found that SE2, SE3 and SE4 share one seasonal shape while SE1 differs.
Here that finding is put to work in forecasting. Same rolling backtest as Part B
(monthly re-fit on the previous 3 years, Jan 2025 - Nov 2026, observed temperature).

Models (log daily demand; every model has its own level per zone):
  separate      - one Fourier + temperature regression per zone (the Part B model)
  pooled_all    - one regression for all four zones: shared seasonal waves, weekday and
                  holiday effects; zone-specific level and temperature response
  pooled_group  - the Part A grouping: SE2-SE4 pooled as above, SE1 on its own
  lgbm_separate - LightGBM per zone (Part B)
  lgbm_global   - one LightGBM for all zones, zone as a feature ("global model"), raw GWh
  lgbm_global_scaled - the same, but each zone's demand is divided by its own average level first
                  (standard practice for global models; the forecast is scaled back afterwards)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part_b_forecast_backtest import add_fourier, F_TEMP, FOURIER, LGB_FEATURES, ZONES, SEED

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
TEST_START, TEST_END = "2025-01-01", "2026-11-30"
import os
TRAIN_MONTHS = int(os.environ.get("TRAIN_MONTHS", 36))  # training window length

# pooled: shared seasonality/weekday/holiday, zone-specific intercept and temperature slopes
F_POOLED = (f"np.log(cons_gwh) ~ C(zone) + {FOURIER} + C(dow) + holiday"
            " + C(zone):hdd + C(zone):I(hdd**2)")
GROUP = {"SE1": "north", "SE2": "south", "SE3": "south", "SE4": "south"}
LABELS = {"separate": "Separate per zone", "pooled_all": "Pooled, all zones",
          "pooled_group": "Pooled by Part A groups", "lgbm_separate": "LightGBM per zone",
          "lgbm_global": "LightGBM global (raw)", "lgbm_global_scaled": "LightGBM global (scaled)"}


def ols_forecast(formula, hist, test):
    fit = smf.ols(formula, data=hist).fit()
    smear = np.mean(np.exp(fit.resid))
    return np.exp(fit.predict(test)).values * smear


def lgbm(hist, test, features):
    mdl = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                            min_child_samples=10, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.9, random_state=SEED, verbose=-1)
    mdl.fit(hist[features], hist["cons_gwh"])
    return mdl.predict(test[features])


def lgbm_scaled(hist, test, features, scale_from):
    """Global LightGBM on demand relative to each zone's own level.
    The level is each zone's mean over the rows from `scale_from` on, a window every zone has,
    so a zone with a short history is scaled over the same period as its neighbours."""
    level = hist[hist["date"] >= scale_from].groupby("zone")["cons_gwh"].mean()
    h = hist.assign(rel=hist["cons_gwh"] / hist["zone"].map(level))
    feats = features + ["zone_cat"]
    h["zone_cat"] = h["zone"].astype("category")
    t = test.assign(zone_cat=pd.Categorical(test["zone"], categories=h["zone_cat"].cat.categories))
    mdl = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                            min_child_samples=10, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.9, random_state=SEED, verbose=-1)
    mdl.fit(h[feats], h["rel"])
    return mdl.predict(t[feats]) * test["zone"].map(level).values


def backtest(df):
    out = []
    for mth in pd.period_range(TEST_START, TEST_END, freq="M"):
        start, end = mth.to_timestamp(), (mth + 1).to_timestamp()
        hist = df[(df["date"] < start) & (df["date"] >= start - pd.DateOffset(months=TRAIN_MONTHS))]
        test = df[(df["date"] >= start) & (df["date"] < end)].copy()
        test["separate"] = np.nan
        test["lgbm_separate"] = np.nan
        for z in ZONES:
            h, m = hist[hist["zone"] == z], test["zone"] == z
            test.loc[m, "separate"] = ols_forecast(F_TEMP, h, test[m])
            test.loc[m, "lgbm_separate"] = lgbm(h, test[m], LGB_FEATURES)
        test["pooled_all"] = ols_forecast(F_POOLED, hist, test)
        test["pooled_group"] = np.nan
        for g in ["north", "south"]:
            zs = [z for z in ZONES if GROUP[z] == g]
            h, m = hist[hist["zone"].isin(zs)], test["zone"].isin(zs)
            formula = F_POOLED if len(zs) > 1 else F_TEMP
            test.loc[m, "pooled_group"] = ols_forecast(formula, h, test[m])
        test["lgbm_global"] = lgbm(hist, test, LGB_FEATURES + ["zone_id"])
        test["lgbm_global_scaled"] = lgbm_scaled(hist, test, LGB_FEATURES, hist["date"].min())
        out.append(test[["date", "zone", "cons_gwh"] + list(LABELS)])
    return pd.concat(out, ignore_index=True)


def score(p):
    rows = []
    for zone, g in list(p.groupby("zone")) + [("All zones", p)]:
        for mdl in LABELS:
            err = g[mdl] - g["cons_gwh"]
            rows.append(dict(zone=zone, model=mdl, MAPE=np.mean(np.abs(err) / g["cons_gwh"]) * 100,
                             RMSE=np.sqrt(np.mean(err ** 2))))
    return pd.DataFrame(rows)


def coefficient_check(df):
    """How different are the zones' temperature responses? Fit on the last 3 years."""
    h = df[df["date"] >= df["date"].max() - pd.DateOffset(years=3)]
    fit = smf.ols(F_POOLED, data=h).fit()
    rows = []
    for z in ZONES:
        b1, b2 = fit.params[f"C(zone)[{z}]:hdd"], fit.params[f"C(zone)[{z}]:I(hdd ** 2)"]
        # % change in demand for one more degree of cold, at 0 C (hdd = 17) and at -10 C (hdd = 27)
        for t, hdd in [(0, 17), (-10, 27)]:
            rows.append(dict(zone=z, temp_c=t, pct_per_degree=(np.exp(b1 + 2 * b2 * hdd) - 1) * 100))
    return pd.DataFrame(rows).pivot(index="zone", columns="temp_c", values="pct_per_degree")


def cold_start(df, new_months=6):
    """A 'new' zone with only `new_months` of history, inside the SE2-SE4 group whose other
    zones have 3 years. Can the pooled model borrow the seasonal shape from its neighbours?"""
    south = [z for z in ZONES if GROUP[z] == "south"]
    rows = []
    for mth in pd.period_range(TEST_START, TEST_END, freq="M"):
        start, end = mth.to_timestamp(), (mth + 1).to_timestamp()
        for z in south:
            others = df[df["zone"].isin([o for o in south if o != z])
                        & (df["date"] < start) & (df["date"] >= start - pd.DateOffset(years=3))]
            own = df[(df["zone"] == z) & (df["date"] < start)
                     & (df["date"] >= start - pd.DateOffset(months=new_months))]
            test = df[(df["zone"] == z) & (df["date"] >= start) & (df["date"] < end)].copy()
            test["own_history_only"] = ols_forecast(F_TEMP.replace(FOURIER, "c1 + s1"), own, test)
            test["lgbm_own_history"] = lgbm(own, test, LGB_FEATURES)
            test["pooled_with_neighbours"] = ols_forecast(F_POOLED, pd.concat([others, own]), test)
            both = pd.concat([others, own])
            test["lgbm_global_with_neighbours"] = lgbm(both, test, LGB_FEATURES + ["zone_id"])
            test["lgbm_scaled_with_neighbours"] = lgbm_scaled(both, test, LGB_FEATURES, own["date"].min())
            rows.append(test)
    p = pd.concat(rows)
    cols = ["own_history_only", "lgbm_own_history", "pooled_with_neighbours", "lgbm_global_with_neighbours",
            "lgbm_scaled_with_neighbours"]
    return pd.DataFrame({c: [np.mean(np.abs(p[c] - p["cons_gwh"]) / p["cons_gwh"]) * 100] for c in cols},
                        index=[f"{new_months} months of own history"])


def plot(s):
    piv = s[s["zone"] != "All zones"].pivot(index="zone", columns="model", values="MAPE")[list(LABELS)]
    ax = piv.rename(columns=LABELS).plot.bar(figsize=(9, 4.5), rot=0)
    ax.set_ylabel("MAPE, % (lower is better)")
    ax.set_title("Separate vs pooled models, out of sample, Jan 2025 - Nov 2026")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(FIGS / "c1_pooled_vs_separate.png", dpi=150)
    plt.close()


def plot_cold_start(cs, separate_mape):
    lab = {"own_history_only": "Own history only (Fourier)", "lgbm_own_history": "Own history only (LightGBM)",
           "pooled_with_neighbours": "Pooled with neighbours (Fourier)",
           "lgbm_global_with_neighbours": "Global LightGBM with neighbours (raw)",
           "lgbm_scaled_with_neighbours": "Global LightGBM with neighbours (scaled)"}
    sty = {"own_history_only": ("#1f77b4", "--"), "lgbm_own_history": ("#2ca02c", "--"),
           "pooled_with_neighbours": ("#1f77b4", "-"), "lgbm_global_with_neighbours": ("#2ca02c", ":"),
           "lgbm_scaled_with_neighbours": ("#2ca02c", "-")}
    x = [3, 6, 12]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in cs.columns:
        ax.plot(x, cs[c].values, marker="o", color=sty[c][0], ls=sty[c][1], lw=2, label=lab[c])
    ax.axhline(separate_mape, color="grey", lw=0.8, ls=":")
    ax.text(3, separate_mape - 0.1, f"Reference: 3 years of own data, {separate_mape:.1f}%", va="top",
            ha="left", fontsize=8, color="grey")
    ax.set_xticks(x)
    ax.set_xticklabels(["3 months", "6 months", "12 months"])
    ax.set_xlabel("History available for the 'new' zone")
    ax.set_ylabel("MAPE, % (lower is better)")
    ax.set_title("Cold start: a new zone borrowing from its neighbours (SE2-SE4)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "c2_cold_start.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    df = add_fourier(pd.read_csv(PANEL, parse_dates=["date"]))
    df = df[df["cons_gwh"].notna() & df["temp_c"].notna()].copy()
    df["zone_id"] = df["zone"].str[-1].astype(int)
    p = backtest(df)
    s = score(p)
    coefs = coefficient_check(df)
    tag = "" if TRAIN_MONTHS == 36 else f"_{TRAIN_MONTHS}m"
    p.to_csv(REPORTS / f"c_predictions{tag}.csv", index=False)
    s.round(3).to_csv(REPORTS / f"c_scores{tag}.csv", index=False)
    if not tag:
        plot(s)
    print(s.pivot(index="zone", columns="model", values="MAPE")[list(LABELS)].round(2).to_string())
    print()
    print(s.pivot(index="zone", columns="model", values="RMSE")[list(LABELS)].round(2).to_string())
    if TRAIN_MONTHS == 36:
        cs = pd.concat([cold_start(df, m) for m in (3, 6, 12)])
        cs.round(3).to_csv(REPORTS / "c_cold_start.csv")
        south = p[p["zone"].isin(["SE2", "SE3", "SE4"])]
        plot_cold_start(cs, np.mean(np.abs(south["separate"] - south["cons_gwh"]) / south["cons_gwh"]) * 100)
        print("\nCold start, MAPE % (SE2-SE4, each treated in turn as the new zone):")
        print(cs.round(2).to_string())
    print("\n% more demand per 1 C colder (pooled model, last 3 years):")
    print(coefs.round(2).to_string())
