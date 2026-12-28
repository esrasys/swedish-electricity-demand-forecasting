"""Part F - Day-ahead hourly demand forecast for SE1-SE4, the way a trading or balancing desk needs it.

Question: with only the information available on the morning before delivery, how well can the
hourly demand of tomorrow be forecast, and how does that compare with the TSO's own day-ahead forecast?

Forecast setup (no look-ahead):
  - Issue time: 10:00 local time on day D-1, before the Nord Pool day-ahead gate closure at 12:00.
  - Target: the 24 (23/25 on DST days) hourly values of day D, i.e. lead times of 14-38 hours.
  - Demand known at issue time: every hour up to D-1 09:00-10:00 local. This assumes real-time
    metering like the TSO's SCADA feed; eSett settled data itself arrives later (see README).
  - Temperature: either observed (an upper bound, "perfect weather forecast") or the weather
    forecast that was actually available one day earlier at the same SMHI station location
    (Open-Meteo previous-runs archive, src/fetch_forecasts.py). Choose with --temp observed | forecast.
    Models are always trained on observed temperature.

Backtest: rolling origin, refit at the start of every month from 2025-01 to 2026-11 on the
previous 3 years, then forecast every day of the month one day ahead.

Models
  1. naive_week    - same hour one week earlier (t - 168 h). The standard floor.
  2. ols_hourly    - the MSc/Tao Hong style regression: one OLS per zone and hour of day on log demand,
                     annual Fourier terms (K=3), day type, holidays, temperature polynomial,
                     smoothed temperature (building inertia), and recency terms (last week's same hour,
                     the D-1 morning level).
  3. lgbm_global   - one LightGBM for all four zones on demand scaled by each zone's recent level
                     (the Part C winner), same inputs.
  4. combo         - simple average of 2 and 3 (forecast combination).
  5. tso           - ENTSO-E / Svenska kraftnat day-ahead total load forecast, if downloaded
                     (src/fetch_entsoe.py). Evaluated against ENTSO-E actual total load, because the
                     TSO forecasts that series, not eSett settled consumption.

Outputs: reports/f_predictions_<temp>.csv, reports/f_scores_<temp>.csv, reports/figures/f*_<temp>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_hourly.csv.gz"
TEMP_FC = ROOT / "data" / "raw" / "forecasts" / "openmeteo_temperature_forecast_SE1-SE4.csv"
ENTSOE = ROOT / "data" / "raw" / "forecasts" / "entsoe_load_SE1-SE4.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
ZONES = ["SE1", "SE2", "SE3", "SE4"]
TEST_START, TEST_END = "2025-01-01", "2026-11-30"
TRAIN_YEARS = 3
ISSUE_HOUR = 10  # local clock; demand up to hour 09 (the 09:00-10:00 hour) of D-1 is known
K = 3
SEED = 42


# ----------------------------------------------------------------------------- data

def load_panel(temp_source: str = "observed") -> pd.DataFrame:
    df = pd.read_csv(PANEL, compression="gzip")
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    loc = pd.to_datetime(df["timestamp_local"].str[:16])  # wall-clock time, offset dropped
    df["date"] = loc.dt.normalize()
    df["doy"] = loc.dt.dayofyear
    df = df.sort_values(["bidding_area", "timestamp_utc"]).reset_index(drop=True)
    df = df.rename(columns={"bidding_area": "zone"})

    if temp_source == "forecast":
        fc = pd.read_csv(TEMP_FC)
        fc["timestamp_utc"] = pd.to_datetime(fc["timestamp_utc"], utc=True)
        df = df.merge(fc[["timestamp_utc", "zone", "temp_fc"]], on=["timestamp_utc", "zone"], how="left")
    # gaps in the station series: interpolate within zone, then fill edges
    df["temperature_c"] = (df.groupby("zone")["temperature_c"]
                             .transform(lambda s: s.interpolate(limit_direction="both")))
    return df


def daytype(df: pd.DataFrame) -> pd.Series:
    """Mon, Tue-Thu, Fri, Sat, Sun/holiday. Bridge days (a weekday between a holiday and a weekend)
    behave like Saturdays in Sweden ("klämdag"), so they get their own flag."""
    dt = np.select([df["is_holiday"] == 1, df["day_of_week"] == 6, df["day_of_week"] == 5,
                    df["day_of_week"] == 4, df["day_of_week"] == 0],
                   ["sun_hol", "sun_hol", "sat", "fri", "mon"], default="tue_thu")
    return pd.Series(dt, index=df.index)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("zone", sort=False)

    # --- calendar
    for j in range(1, K + 1):
        df[f"c{j}"] = np.cos(2 * np.pi * j * df["doy"] / 365.25)
        df[f"s{j}"] = np.sin(2 * np.pi * j * df["doy"] / 365.25)
    df["daytype"] = daytype(df)
    day = df.groupby(["zone", "date"], sort=False)["is_holiday"].max().rename("hol").reset_index()
    day = day.sort_values(["zone", "date"])
    day["hol_prev"] = day.groupby("zone")["hol"].shift(1)
    day["hol_next"] = day.groupby("zone")["hol"].shift(-1)
    df = df.merge(day[["zone", "date", "hol_prev", "hol_next"]], on=["zone", "date"], how="left")
    wd = df["day_of_week"] < 5
    df["bridge"] = (wd & (df["is_holiday"] == 0) &
                    (((df["hol_prev"] == 1) & (df["day_of_week"] == 4)) |
                     ((df["hol_next"] == 1) & (df["day_of_week"] == 0)))).astype(int)
    # Swedish industrial holiday (weeks 28-31) and Christmas-New Year
    week = pd.to_datetime(df["date"]).dt.isocalendar().week.astype(int).values
    df["summer_hol"] = ((week >= 28) & (week <= 31)).astype(int)
    md = pd.to_datetime(df["date"]).dt.strftime("%m-%d")
    df["xmas"] = ((md >= "12-24") | (md <= "01-06")).astype(int)

    # --- temperature (value at the target hour, daily mean, smoothed history)
    df["hdh"] = np.clip(17 - df["temperature_c"], 0, None)
    dtemp = df.groupby(["zone", "date"], sort=False)["temperature_c"].mean().rename("t_day").reset_index()
    dtemp = dtemp.sort_values(["zone", "date"])
    dtemp["t_day_lag1"] = dtemp.groupby("zone")["t_day"].shift(1)
    dtemp["t_day_lag2"] = dtemp.groupby("zone")["t_day"].shift(2)
    # exponential smoothing of daily mean temperature: cold buildings stay cold after a cold spell
    dtemp["t_smooth"] = dtemp.groupby("zone")["t_day"].transform(lambda s: s.ewm(alpha=0.3).mean())
    df = df.merge(dtemp, on=["zone", "date"], how="left")
    df["hdd_day"] = np.clip(17 - df["t_day"], 0, None)

    # --- recency: only what is known at D-1 10:00 local
    g = df.groupby("zone", sort=False)
    df["lag48"] = g["demand_mw"].shift(48)    # same hour on D-2 (always before the cutoff)
    df["lag168"] = g["demand_mw"].shift(168)  # same hour one week earlier
    morning = (df[df["hour"] < ISSUE_HOUR].groupby(["zone", "date"])["demand_mw"].mean()
                 .rename("morning").reset_index())
    last = (df[df["hour"] == ISSUE_HOUR - 1].groupby(["zone", "date"])["demand_mw"].mean()
              .rename("last_obs").reset_index())
    rec = morning.merge(last, on=["zone", "date"]).sort_values(["zone", "date"])
    rec["morning_w"] = rec.groupby("zone")["morning"].shift(7)  # same weekday a week before D-1
    rec["date"] = rec["date"] + pd.Timedelta(days=1)            # D-1 information used for day D
    df = df.merge(rec.rename(columns={"morning": "morning_d1", "last_obs": "last_d1",
                                      "morning_w": "morning_d8"}),
                  on=["zone", "date"], how="left")
    # zone level for scaling: mean of the 28 days ending on D-2 (known at issue time)
    lvl = df.groupby(["zone", "date"])["demand_mw"].mean().rename("dmean").reset_index()
    lvl = lvl.sort_values(["zone", "date"])
    lvl["level"] = lvl.groupby("zone")["dmean"].transform(lambda s: s.shift(2).rolling(28).mean())
    df = df.merge(lvl[["zone", "date", "level"]], on=["zone", "date"], how="left")
    df["morning_ratio"] = df["morning_d1"] / df["morning_d8"]
    return df.sort_values(["zone", "timestamp_utc"]).reset_index(drop=True)


def use_forecast_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the delivery-day temperature inputs by the weather forecast issued about one day
    earlier. Models are trained on observed temperature and fed forecasts at test time (ex-post
    training, ex-ante testing), as in operations. Earlier days keep observed values."""
    d = df.copy()
    fc = d.groupby("zone")["temp_fc"].transform(lambda s: s.interpolate(limit_direction="both"))
    t_day_fc = fc.groupby([d["zone"], d["date"]]).transform("mean")
    d["t_smooth"] = d["t_smooth"] + 0.3 * (t_day_fc - d["t_day"])  # last EWM step, alpha = 0.3
    d["temperature_c"], d["t_day"] = fc, t_day_fc
    d["hdh"] = np.clip(17 - d["temperature_c"], 0, None)
    d["hdd_day"] = np.clip(17 - d["t_day"], 0, None)
    return d


# ----------------------------------------------------------------------------- models

DAYTYPES = ["mon", "tue_thu", "fri", "sat", "sun_hol"]


def ols_design(d: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(index=d.index)
    for c in DAYTYPES:  # full dummy set, no global intercept
        X[c] = (d["daytype"] == c).astype(float)
    t = d["temperature_c"]
    X = X.assign(**{c: d[c] for c in ["c1", "s1", "c2", "s2", "c3", "s3", "temperature_c",
                                       "hdd_day", "t_smooth", "t_day_lag1", "bridge",
                                       "summer_hol", "xmas"]})
    X["t2"], X["t3"] = t ** 2 / 10, t ** 3 / 100
    X["log_lag168"] = np.log(d["lag168"])
    X["log_morning"] = np.log(d["morning_d1"])
    X["log_mratio"] = np.log(d["morning_ratio"])
    X["fourier_x_t"] = d["c1"] * t  # temperature response changes over the year (lighting, ventilation)
    return X.to_numpy(dtype=float)


def fit_predict_ols(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=test.index)
    for (z, h), tr in train.groupby(["zone", "hour"]):
        te = test[(test["zone"] == z) & (test["hour"] == h)]
        if te.empty:
            continue
        X, y = ols_design(tr), np.log(tr["demand_mw"].to_numpy())
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        smear = np.mean(np.exp(resid))  # Duan smearing: log-scale mean -> MW mean
        out.loc[te.index] = np.exp(ols_design(te) @ beta) * smear
    return out


LGB_FEATURES = ["zone_id", "hour", "day_of_week", "daytype_id", "is_holiday", "bridge", "summer_hol",
                "xmas", "doy", "is_dst", "temperature_c", "hdh", "t_day", "t_day_lag1", "t_day_lag2",
                "t_smooth", "hdd_day", "s_lag48", "s_lag168", "s_morning", "s_last", "morning_ratio"]


def lgb_frame(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["zone_id"] = d["zone"].map({z: i for i, z in enumerate(ZONES)})
    X["daytype_id"] = d["daytype"].map({c: i for i, c in enumerate(DAYTYPES)})
    for c in ["hour", "day_of_week", "is_holiday", "bridge", "summer_hol", "xmas", "doy", "is_dst",
              "temperature_c", "hdh", "t_day", "t_day_lag1", "t_day_lag2", "t_smooth", "hdd_day",
              "morning_ratio"]:
        X[c] = d[c]
    for src, dst in [("lag48", "s_lag48"), ("lag168", "s_lag168"),
                     ("morning_d1", "s_morning"), ("last_d1", "s_last")]:
        X[dst] = d[src] / d["level"]
    return X[LGB_FEATURES]


def fit_predict_lgb(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    params = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  seed=SEED, verbose=-1, num_threads=4)
    ds = lgb.Dataset(lgb_frame(train), train["demand_mw"] / train["level"],
                     categorical_feature=["zone_id", "daytype_id"])
    model = lgb.train(params, ds, num_boost_round=800)
    return pd.Series(model.predict(lgb_frame(test)) * test["level"].to_numpy(), index=test.index)


# ----------------------------------------------------------------------------- backtest

NEEDED = ["lag168", "morning_d1", "morning_d8", "last_d1", "level", "t_day_lag1", "t_day_lag2",
          "temperature_c"]


def backtest(df: pd.DataFrame, temp_source: str = "observed") -> pd.DataFrame:
    ok = df.dropna(subset=NEEDED + ["demand_mw"])
    test_all = use_forecast_temperature(ok) if temp_source == "forecast" else ok
    months = pd.date_range(TEST_START, TEST_END, freq="MS")
    parts = []
    for m in months:
        m_end = m + pd.offsets.MonthEnd(0)
        train = ok[(ok["date"] >= m - pd.DateOffset(years=TRAIN_YEARS)) & (ok["date"] < m)]
        # data of day D-1 after 10:00 is not used: training rows end on the last full day before
        # the month, and every feature of a test row is built from D-1 morning or earlier.
        test = test_all[(test_all["date"] >= m) & (test_all["date"] <= m_end)]
        if test.empty:
            continue
        out = test[["timestamp_utc", "timestamp_local", "date", "zone", "hour", "demand_mw",
                    "temperature_c"]].copy()
        out["naive_week"] = test["lag168"]
        out["ols_hourly"] = fit_predict_ols(train, test)
        out["lgbm_global"] = fit_predict_lgb(train, test)
        out["combo"] = out[["ols_hourly", "lgbm_global"]].mean(axis=1)
        parts.append(out)
        print(f"{m:%Y-%m}: n={len(test)}", flush=True)
    return pd.concat(parts, ignore_index=True)


def scores(pred: pd.DataFrame, models: list[str], target: str = "demand_mw") -> pd.DataFrame:
    rows = []
    groups = [("All zones", pred)] + [(z, pred[pred["zone"] == z]) for z in ZONES]
    for name, d in groups:
        for m in models:
            e = d[m] - d[target]
            ok = e.notna()
            # daily peak hour: error at the hour with the highest actual demand each day
            idx = d.loc[ok].groupby(["zone", "date"])[target].idxmax()
            pk = (d.loc[idx, m] - d.loc[idx, target]).abs() / d.loc[idx, target]
            rows.append(dict(zone=name, model=m,
                             MAPE=round(100 * (e[ok].abs() / d.loc[ok, target]).mean(), 3),
                             RMSE_MW=round(float(np.sqrt((e[ok] ** 2).mean())), 1),
                             bias_pct=round(100 * e[ok].sum() / d.loc[ok, target].sum(), 3),
                             peak_hour_MAPE=round(100 * pk.mean(), 3), n=int(ok.sum())))
    return pd.DataFrame(rows)


def add_tso(pred: pd.DataFrame) -> pd.DataFrame | None:
    """Join ENTSO-E day-ahead forecast and actual total load, if downloaded."""
    if not ENTSOE.exists():
        return None
    e = pd.read_csv(ENTSOE, parse_dates=["timestamp_utc"])
    e["timestamp_utc"] = pd.to_datetime(e["timestamp_utc"], utc=True)
    p = pred.merge(e[["timestamp_utc", "zone", "entsoe_forecast_mw", "entsoe_actual_mw"]],
                   on=["timestamp_utc", "zone"], how="inner")
    p = p.rename(columns={"entsoe_forecast_mw": "tso"})
    # Our models forecast eSett consumption. To compare on ENTSO-E's target, rescale each of our
    # forecasts by the ratio of the two series over the 28 days before the forecast month
    # (known at forecast time): ENTSO-E total load includes grid losses that eSett does not.
    p["month"] = p["date"].dt.to_period("M")
    full = pred.merge(e[["timestamp_utc", "zone", "entsoe_actual_mw"]], on=["timestamp_utc", "zone"])
    full["month"] = full["date"].dt.to_period("M")
    ratio = (full.groupby(["zone", "month"])[["entsoe_actual_mw", "demand_mw"]].sum()
                 .pipe(lambda r: r["entsoe_actual_mw"] / r["demand_mw"])
                 .groupby(level="zone").shift(1).rename("ratio").reset_index())
    p = p.merge(ratio, on=["zone", "month"], how="left")
    for m in ["naive_week", "ols_hourly", "lgbm_global", "combo"]:
        p[m] = p[m] * p["ratio"]
    return p.dropna(subset=["ratio", "tso", "entsoe_actual_mw"])


def figures(pred: pd.DataFrame, tag: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    models = ["naive_week", "ols_hourly", "lgbm_global", "combo"]
    # f1: MAPE by hour of day
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in models:
        ape = (pred[m] - pred["demand_mw"]).abs() / pred["demand_mw"] * 100
        ape.groupby(pred["hour"]).mean().plot(ax=ax, label=m, marker="o", ms=3)
    ax.set(xlabel="Local hour of delivery day", ylabel="MAPE (%)",
           title=f"Day-ahead error by hour, all zones ({tag} temperature)")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / f"f1_mape_by_hour_{tag}.png", dpi=150); plt.close(fig)
    # f2: SE3, coldest week of the test period
    se3 = pred[pred["zone"] == "SE3"].copy()
    wk = se3.groupby(pd.Grouper(key="date", freq="W"))["temperature_c"].mean().idxmin()
    w = se3[(se3["date"] > wk - pd.Timedelta(days=7)) & (se3["date"] <= wk)]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = pd.to_datetime(w["timestamp_local"].str[:16])
    ax.plot(x, w["demand_mw"], color="black", lw=2, label="actual")
    for m in ["ols_hourly", "lgbm_global", "combo"]:
        ax.plot(x, w[m], lw=1, label=m)
    ax.set(ylabel="MW", title=f"SE3, coldest week in the test period ({tag} temperature)")
    ax.legend(frameon=False, ncol=4); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / f"f2_se3_cold_week_{tag}.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", choices=["observed", "forecast"], default="observed")
    args = ap.parse_args()
    df = add_features(load_panel(args.temp))
    pred = backtest(df, args.temp)
    REPORTS.mkdir(exist_ok=True)
    pred.to_csv(REPORTS / f"f_predictions_{args.temp}.csv.gz", index=False, float_format="%.1f")
    models = ["naive_week", "ols_hourly", "lgbm_global", "combo"]
    sc = scores(pred, models)
    sc.to_csv(REPORTS / f"f_scores_{args.temp}.csv", index=False)
    print(sc.to_string(index=False))
    figures(pred, args.temp)
    tso = add_tso(pred)
    if tso is not None:
        st = scores(tso, models + ["tso"], target="entsoe_actual_mw")
        st.to_csv(REPORTS / f"f_scores_vs_tso_{args.temp}.csv", index=False)
        print("\nOn ENTSO-E actual total load:\n", st.to_string(index=False))


if __name__ == "__main__":
    main()
