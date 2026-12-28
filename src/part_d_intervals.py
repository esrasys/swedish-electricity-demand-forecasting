"""Part D (blog part 3) - How sure is the forecast? 90% prediction intervals.

Same rolling backtest as Part B: re-fit at the start of every month Jan 2025 - Nov 2026
on the previous 3 years, forecast every day of the month, observed temperature.
The point forecast is the Part B "Fourier + temperature" model (log scale).

Interval methods (nominal 90%):
  ols         - textbook regression prediction interval (assumes independent normal errors)
  conformal   - split conformal: hold out the last 365 days of the training window, refit on
                the rest, measure the out-of-sample log errors, take their 90% quantile;
                then refit on the full window and put that band around the forecast
  conformal_s - the same, but with a separate quantile for the heating season (Oct-Mar)
                and the rest of the year ("Mondrian" conformal)
  conformal_t - the same, but with separate quantiles for cold, mild and warm days
                (bottom 20%, middle 60% and top 20% of temperatures in the calibration year)
  lgbm_q      - LightGBM quantile regression for the 5% and 95% quantiles
  cqr         - conformalized quantile regression (Romano, Patterson & Candes 2019): fit the LightGBM
                quantiles without the last 365 days, measure how far the actual values fall outside
                them there, and widen the refitted quantiles by that amount

Scores: coverage (should be close to 90%), average width (% of demand), and the
interval (Winkler) score, which rewards narrow intervals and penalises misses (lower is better).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part_b_forecast_backtest import add_fourier, F_TEMP, LGB_FEATURES, ZONES, SEED

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_daily.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
TEST_START, TEST_END = "2025-01-01", "2026-11-30"
ALPHA = 0.10                      # 90% intervals
CAL_DAYS = 365
LABELS = {"ols": "Textbook regression interval", "conformal": "Conformal",
          "conformal_s": "Conformal by season", "conformal_t": "Conformal by temperature band",
          "lgbm_q": "LightGBM quantiles", "cqr": "Conformalized LightGBM quantiles (CQR)"}


def heating(dates):
    return dates.dt.month.isin([10, 11, 12, 1, 2, 3])


def conformal_q(errors, alpha=ALPHA):
    n = len(errors)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)   # finite-sample correction
    return np.quantile(np.abs(errors), level)


def intervals_for_month(hist, test):
    out = test[["date", "zone", "cons_gwh", "temp_c"]].copy()
    fit = smf.ols(F_TEMP, data=hist).fit()
    smear = np.mean(np.exp(fit.resid))
    logp = fit.predict(test).values
    out["point"] = np.exp(logp) * smear

    pi = fit.get_prediction(test).summary_frame(alpha=ALPHA)
    out["ols_lo"], out["ols_hi"] = np.exp(pi["obs_ci_lower"].values), np.exp(pi["obs_ci_upper"].values)

    cut = hist["date"].max() - pd.Timedelta(days=CAL_DAYS)
    tr, cal = hist[hist["date"] <= cut], hist[hist["date"] > cut]
    fit_tr = smf.ols(F_TEMP, data=tr).fit()
    err = np.log(cal["cons_gwh"].values) - fit_tr.predict(cal).values
    q = conformal_q(err)
    out["conformal_lo"], out["conformal_hi"] = np.exp(logp - q), np.exp(logp + q)

    cal_heat = heating(cal["date"]).values
    q_heat, q_rest = conformal_q(err[cal_heat]), conformal_q(err[~cal_heat])
    qs = np.where(heating(test["date"]).values, q_heat, q_rest)
    out["conformal_s_lo"], out["conformal_s_hi"] = np.exp(logp - qs), np.exp(logp + qs)

    lo_t, hi_t = np.quantile(cal["temp_c"], [0.2, 0.8])
    band = lambda t: np.where(t < lo_t, 0, np.where(t > hi_t, 2, 1))
    cal_band, test_band = band(cal["temp_c"].values), band(test["temp_c"].values)
    q_band = {b: conformal_q(err[cal_band == b]) for b in (0, 1, 2)}
    qt = np.array([q_band[b] for b in test_band])
    out["conformal_t_lo"], out["conformal_t_hi"] = np.exp(logp - qt), np.exp(logp + qt)

    def qmodel(data, a):
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=600, learning_rate=0.03,
                              num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, random_state=SEED, verbose=-1)
        return m.fit(data[LGB_FEATURES], data["cons_gwh"])

    lo_m, hi_m = qmodel(hist, ALPHA / 2), qmodel(hist, 1 - ALPHA / 2)
    out["lgbm_q_lo"], out["lgbm_q_hi"] = lo_m.predict(test[LGB_FEATURES]), hi_m.predict(test[LGB_FEATURES])

    # CQR: conformity score = how far the actual value falls outside the quantile band (negative inside)
    lo_c, hi_c = qmodel(tr, ALPHA / 2), qmodel(tr, 1 - ALPHA / 2)
    y_cal = cal["cons_gwh"].values
    score = np.maximum(lo_c.predict(cal[LGB_FEATURES]) - y_cal, y_cal - hi_c.predict(cal[LGB_FEATURES]))
    n = len(score)
    q_cqr = np.quantile(score, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n))
    out["cqr_lo"], out["cqr_hi"] = out["lgbm_q_lo"] - q_cqr, out["lgbm_q_hi"] + q_cqr
    return out


def backtest(df):
    res = []
    for zone in ZONES:
        z = df[df["zone"] == zone]
        for mth in pd.period_range(TEST_START, TEST_END, freq="M"):
            start, end = mth.to_timestamp(), (mth + 1).to_timestamp()
            hist = z[(z["date"] < start) & (z["date"] >= start - pd.DateOffset(years=3))]
            test = z[(z["date"] >= start) & (z["date"] < end)]
            if len(test):
                res.append(intervals_for_month(hist, test))
    return pd.concat(res, ignore_index=True)


def score(p, by=None):
    rows = []
    groups = [("All", p)] if by is None else list(p.groupby(by))
    for key, g in groups:
        y = g["cons_gwh"].values
        for m in LABELS:
            lo, hi = g[f"{m}_lo"].values, g[f"{m}_hi"].values
            width = hi - lo
            winkler = width + (2 / ALPHA) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
            rows.append(dict(group=key, method=m, coverage=np.mean((y >= lo) & (y <= hi)) * 100,
                             width_pct=np.mean(width / y) * 100, interval_score=np.mean(winkler / y) * 100))
    return pd.DataFrame(rows)


def plots(p, by_temp):
    piv = by_temp.pivot(index="method", columns="group", values="coverage").loc[list(LABELS)]
    piv.index = [LABELS[m] for m in piv.index]
    ax = piv.plot.barh(figsize=(9, 4.5), color=["#1f77b4", "#bbbbbb", "#d62728"])
    ax.axvline(90, color="black", ls="--", lw=1)
    ax.text(89.5, len(piv) - 0.45, "target 90%", fontsize=8, ha="right", va="center")
    ax.set_xlim(50, 100)
    ax.set_xlabel("Days where the actual value fell inside the interval (%)")
    ax.set_title("Coverage of 90% intervals on cold, mild and warm days")
    ax.legend(title=None, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGS / "d1_coverage_by_temperature.png", dpi=150)
    plt.close()

    w = p[(p["zone"] == "SE3") & (p["date"] >= "2025-11-01") & (p["date"] < "2026-03-01")]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(w["date"], w["conformal_t_lo"], w["conformal_t_hi"], color="#1f77b4", alpha=0.2,
                    label="90% interval (conformal by temperature band)")
    ax.plot(w["date"], w["ols_lo"], color="#d62728", lw=0.8, ls="--", label="Textbook interval")
    ax.plot(w["date"], w["ols_hi"], color="#d62728", lw=0.8, ls="--")
    ax.plot(w["date"], w["point"], color="#1f77b4", lw=1, label="Forecast")
    miss = (w["cons_gwh"] < w["conformal_t_lo"]) | (w["cons_gwh"] > w["conformal_t_hi"])
    ax.plot(w["date"], w["cons_gwh"], color="black", lw=1.2, label="Actual")
    ax.scatter(w.loc[miss, "date"], w.loc[miss, "cons_gwh"], color="black", s=18, zorder=5,
               label="Outside the interval")
    ax.set_ylabel("GWh/day")
    ax.set_title("SE3 (Stockholm region), winter 2025/26: forecast with 90% intervals")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "d2_se3_intervals.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    df = add_fourier(pd.read_csv(PANEL, parse_dates=["date"]))
    df = df[df["cons_gwh"].notna() & df["temp_c"].notna()].copy()
    p = backtest(df)
    p["season"] = np.where(heating(p["date"]), "Heating season (Oct-Mar)", "Rest of year (Apr-Sep)")
    p["temp_band"] = p.groupby("zone")["temp_c"].transform(
        lambda t: pd.cut(t.rank(pct=True), [0, 0.2, 0.8, 1], labels=["Coldest 20%", "Middle 60%", "Warmest 20%"]))
    overall, by_season, by_zone = score(p), score(p, "season"), score(p, "zone")
    by_temp = score(p, "temp_band")
    p.to_csv(REPORTS / "d_intervals.csv", index=False)
    pd.concat([overall, by_season, by_zone, by_temp]).round(2).to_csv(REPORTS / "d_scores.csv", index=False)
    plots(p, by_temp)
    for name, t in [("Overall", overall), ("By season", by_season), ("By temperature", by_temp), ("By zone", by_zone)]:
        print(f"\n{name}")
        print(t.round(2).to_string(index=False))
