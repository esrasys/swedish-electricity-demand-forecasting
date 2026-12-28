"""Part B - Does the periodic model forecast? Out-of-sample backtest against benchmarks.

Setup (rolling origin):
  - Test period: every month from 2025-01 to 2026-11.
  - At the start of each test month, each model is re-fitted on the previous 3 years only
    and forecasts every day of that month (horizon 1-31 days).
  - Temperature for the forecast month is taken as observed ("perfect weather forecast").
    In real operations a weather forecast is used, so these errors are a lower bound.

Models per zone:
  1. Seasonal naive  - same weekday one year earlier (t - 364 days).
  2. Fourier         - the MSc periodic model on daily data: annual harmonics (K=3)
                       + weekday + public holiday, log scale.
  3. Fourier + temp  - adds heating degree days (base 17 C) and its square.
  4. LightGBM        - gradient boosting on the same calendar and temperature inputs.

Metrics: MAPE (%) and RMSE (GWh/day), by zone and overall.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
ZONES = ["SE1", "SE2", "SE3", "SE4"]
TEST_START, TEST_END = "2025-01-01", "2026-11-30"
TRAIN_YEARS = 3
K = 3
SEED = 42


def add_fourier(df: pd.DataFrame, k: int = K) -> pd.DataFrame:
    t = df["doy"] / 365.25
    for j in range(1, k + 1):
        df[f"c{j}"] = np.cos(2 * np.pi * j * t)
        df[f"s{j}"] = np.sin(2 * np.pi * j * t)
    return df


FOURIER = " + ".join(f"c{j} + s{j}" for j in range(1, K + 1))
F_CAL = f"np.log(cons_gwh) ~ {FOURIER} + C(dow) + holiday"
F_TEMP = F_CAL + " + hdd + I(hdd**2)"
LGB_FEATURES = ["doy", "dow", "holiday", "temp_c", "hdd", "month"]


def forecast_month(hist: pd.DataFrame, test: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    out = test[["date", "zone", "cons_gwh"]].copy()
    # 1. seasonal naive
    lag = full.set_index("date")["cons_gwh"]
    out["naive_364"] = test["date"].map(lambda d: lag.get(d - pd.Timedelta(days=364), np.nan)).values
    # 2-3. periodic regressions (log scale, smearing correction for the mean)
    for name, formula in [("fourier", F_CAL), ("fourier_temp", F_TEMP)]:
        fit = smf.ols(formula, data=hist).fit()
        smear = np.mean(np.exp(fit.resid))
        out[name] = np.exp(fit.predict(test)).values * smear
    # 4. LightGBM
    mdl = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                            min_child_samples=10, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.9, random_state=SEED, verbose=-1)
    mdl.fit(hist[LGB_FEATURES], hist["cons_gwh"])
    out["lightgbm"] = mdl.predict(test[LGB_FEATURES])
    return out


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    preds = []
    months = pd.period_range(TEST_START, TEST_END, freq="M")
    for zone in ZONES:
        z = df[(df["zone"] == zone) & df["cons_gwh"].notna() & df["temp_c"].notna()].copy()
        for mth in months:
            start = mth.to_timestamp()
            end = (mth + 1).to_timestamp()
            hist = z[(z["date"] < start) & (z["date"] >= start - pd.DateOffset(years=TRAIN_YEARS))]
            test = z[(z["date"] >= start) & (z["date"] < end)]
            if len(test):
                preds.append(forecast_month(hist, test, z))
    return pd.concat(preds, ignore_index=True)


def score(p: pd.DataFrame) -> pd.DataFrame:
    models = ["naive_364", "fourier", "fourier_temp", "lightgbm"]
    rows = []
    for zone, g in list(p.groupby("zone")) + [("All zones", p)]:
        for mdl in models:
            gg = g.dropna(subset=[mdl])
            err = gg[mdl] - gg["cons_gwh"]
            rows.append(dict(zone=zone, model=mdl,
                             MAPE=np.mean(np.abs(err) / gg["cons_gwh"]) * 100,
                             RMSE=np.sqrt(np.mean(err ** 2)), n=len(gg)))
    return pd.DataFrame(rows)


def plots(p: pd.DataFrame, s: pd.DataFrame):
    labels = {"naive_364": "Seasonal naive", "fourier": "Fourier (MSc method)",
              "fourier_temp": "Fourier + temperature", "lightgbm": "LightGBM"}
    piv = s[s["zone"] != "All zones"].pivot(index="zone", columns="model", values="MAPE")[list(labels)]
    ax = piv.rename(columns=labels).plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylabel("MAPE, % (lower is better)")
    ax.set_title("Out-of-sample error, Jan 2025 - Nov 2026, monthly re-fit")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGS / "b1_mape_by_zone.png", dpi=150)
    plt.close()

    w = p[(p["zone"] == "SE3") & (p["date"] >= "2025-11-01") & (p["date"] < "2026-03-01")]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(w["date"], w["cons_gwh"], color="black", lw=1.5, label="Actual")
    for c in ["fourier", "fourier_temp", "lightgbm"]:
        ax.plot(w["date"], w[c], lw=1, label=labels[c])
    ax.set_ylabel("GWh/day")
    ax.set_title("SE3 (Stockholm region), winter 2025/26: forecasts vs actual")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "b2_se3_winter.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    df = add_fourier(pd.read_csv(PANEL, parse_dates=["date"]))
    p = backtest(df)
    s = score(p)
    p.to_csv(REPORTS / "b_predictions.csv", index=False)
    s.round(3).to_csv(REPORTS / "b_scores.csv", index=False)
    plots(p, s)
    print(s.pivot(index="zone", columns="model", values="MAPE").round(2).to_string())
    print()
    print(s.pivot(index="zone", columns="model", values="RMSE").round(2).to_string())
