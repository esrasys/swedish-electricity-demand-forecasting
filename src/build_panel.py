"""Build a clean daily panel: Swedish bidding zones SE1-SE4 x days.

Inputs (data/raw/):
  esett_consumption_daily_SE1-SE4.csv  - eSett Open Data, aggregated consumption (MWh/day)
  smhi_temperature_daily_SE1-SE4.csv   - SMHI Open Data, daily mean air temperature (C)

Output (data/processed/):
  panel_daily.csv - one row per zone and day, consumption in GWh, temperature,
                    calendar features and Swedish public holidays.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import holidays

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# One weather station per bidding zone (largest city in the zone)
STATIONS = {
    "SE1": "Luleå-Kallax Flygplats (162860)",
    "SE2": "Sundsvall-Timrå Flygplats (127310)",
    "SE3": "Stockholm-Observatoriekullen A (98230)",
    "SE4": "Malmö A (52350)",
}
HDD_BASE = 17.0  # heating degree days base temperature (C), common Nordic convention


def load() -> pd.DataFrame:
    cons = pd.read_csv(RAW / "esett_consumption_daily_SE1-SE4.csv", parse_dates=["date"])
    temp = pd.read_csv(RAW / "smhi_temperature_daily_SE1-SE4.csv", parse_dates=["date"])
    # the eSett API end date is inclusive, so yearly downloads repeat each 1 January
    dup = cons.duplicated(["date", "zone"], keep=False)
    if dup.any():
        spread = cons[dup].groupby(["date", "zone"])["total_mwh"].agg(lambda x: x.max() - x.min()).max()
        print(f"Dropping {int(cons.duplicated(['date', 'zone']).sum())} duplicate zone-days "
              f"(max difference between copies: {spread:.3f} MWh)")
        cons = cons.drop_duplicates(["date", "zone"], keep="last")
    df = cons.merge(temp, on=["date", "zone"], how="left")
    df["cons_gwh"] = df["total_mwh"] / 1000.0
    return df.sort_values(["zone", "date"]).reset_index(drop=True)


def check_and_fill(df: pd.DataFrame) -> pd.DataFrame:
    """Report gaps; fill short temperature gaps by linear interpolation within zone."""
    report = []
    full = []
    for zone, g in df.groupby("zone"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(idx)
        g["zone"] = zone
        n_missing_cons = int(g["cons_gwh"].isna().sum())
        n_missing_temp = int(g["temp_c"].isna().sum())
        g["temp_imputed"] = g["temp_c"].isna()
        g["temp_c"] = g["temp_c"].interpolate(limit=5, limit_direction="both")
        # robust outlier flag on consumption: > 5 MADs from a 15-day rolling median
        med = g["cons_gwh"].rolling(15, center=True, min_periods=5).median()
        mad = (g["cons_gwh"] - med).abs().rolling(15, center=True, min_periods=5).median()
        g["cons_outlier"] = ((g["cons_gwh"] - med).abs() > 5 * 1.4826 * mad).fillna(False)
        report.append(
            dict(zone=zone, days=len(g), missing_cons=n_missing_cons,
                 missing_temp=n_missing_temp, temp_still_missing=int(g["temp_c"].isna().sum()),
                 outliers=int(g["cons_outlier"].sum()))
        )
        full.append(g.rename_axis("date").reset_index())
    print(pd.DataFrame(report).to_string(index=False))
    return pd.concat(full, ignore_index=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    years = range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1)
    se_holidays = holidays.country_holidays("SE", years=years)
    df["dow"] = df["date"].dt.dayofweek          # 0 = Monday
    df["doy"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    # Swedish "holidays" lists every Sunday as a holiday; keep only named public holidays
    df["holiday"] = df["date"].map(lambda d: (d in se_holidays) and se_holidays.get(d) != "Söndag").astype(int)
    df["hdd"] = np.maximum(HDD_BASE - df["temp_c"], 0)
    return df


if __name__ == "__main__":
    panel = add_features(check_and_fill(load()))
    cols = ["date", "zone", "cons_gwh", "temp_c", "hdd", "dow", "doy", "month", "year",
            "holiday", "temp_imputed", "cons_outlier"]
    panel[cols].to_csv(OUT / "panel_daily.csv", index=False)
    print(f"\nSaved {len(panel):,} rows to {OUT / 'panel_daily.csv'}")
    print(panel.groupby(["zone", "year"])["cons_gwh"].sum().unstack(0).round(0).to_string())
