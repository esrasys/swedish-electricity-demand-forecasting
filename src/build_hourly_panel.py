"""
Build the hourly analytical panel (one row per bidding area and UTC hour) and a data-quality report.

Inputs (data/raw/, fetched 11 Dec 2026 through the desktop browser because the shell cannot reach the APIs):
  esett_consumption_hourly_SE1-SE4.csv  eSett Open Data EXP15/Aggregate, resolution=hour, one MBA per request.
                                        Values are MWh per hour (negative = consumption). From 1 Oct 2025 the
                                        underlying settlement is 15-minute; eSett returns the hourly sum.
  smhi_temperature_hourly_SE1-SE4.csv   SMHI Open Data parameter 1 (air temperature, hourly, UTC),
                                        corrected-archive + latest-months, one station per zone.
Outputs:
  data/processed/panel_hourly.csv.gz
  reports/data_quality_hourly.md
"""
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, REP = ROOT / "data/raw", ROOT / "data/processed", ROOT / "reports"
OUT.mkdir(exist_ok=True)
HDD_BASE = 17.0
STATIONS = {"SE1": "Luleå-Kallax Flygplats (162860)", "SE2": "Sundsvall-Timrå Flygplats (127310)",
            "SE3": "Stockholm-Observatoriekullen A (98230)", "SE4": "Malmö A (52350)"}

def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25; g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * m + 114) // 31; dy = (h + l - 7 * m + 114) % 31 + 1
    return date(y, mo, dy)

def swedish_holidays(years):
    """Public holidays plus de facto non-working eves (Midsummer, Christmas and New Year's Eve)."""
    out = {}
    for y in years:
        e = easter(y)
        mid = next(date(y, 6, d) for d in range(19, 26) if date(y, 6, d).weekday() == 4)
        saints = next(date(y, 10, 31) + timedelta(d) for d in range(7) if (date(y, 10, 31) + timedelta(d)).weekday() == 5)
        for d, n in [(date(y,1,1),"Nyårsdagen"),(date(y,1,6),"Trettondedag jul"),(e-timedelta(2),"Långfredagen"),
                     (e,"Påskdagen"),(e+timedelta(1),"Annandag påsk"),(date(y,5,1),"Första maj"),
                     (e+timedelta(39),"Kristi himmelfärd"),(e+timedelta(49),"Pingstdagen"),(date(y,6,6),"Nationaldagen"),
                     (mid,"Midsommarafton"),(mid+timedelta(1),"Midsommardagen"),(saints,"Alla helgons dag"),
                     (date(y,12,24),"Julafton"),(date(y,12,25),"Juldagen"),(date(y,12,26),"Annandag jul"),(date(y,12,31),"Nyårsafton")]:
            out[d] = n
    return out

# ---------- load ----------
el = pd.read_csv(RAW / "esett_consumption_hourly_SE1-SE4.csv")
el["timestamp_utc"] = pd.to_datetime(el.timestamp_utc, utc=True)
tp = pd.read_csv(RAW / "smhi_temperature_hourly_SE1-SE4.csv")
tp["timestamp_utc"] = pd.to_datetime(tp.timestamp_utc, utc=True)

qc = {}
qc["el_rows"] = len(el); qc["el_dupes"] = int(el.duplicated(["bidding_area", "timestamp_utc"]).sum())
qc["tp_rows"] = len(tp); qc["tp_dupes"] = int(tp.duplicated(["bidding_area", "timestamp_utc"]).sum())
el = el.drop_duplicates(["bidding_area", "timestamp_utc"]); tp = tp.drop_duplicates(["bidding_area", "timestamp_utc"])

# eSett local timestamp must equal UTC converted to Europe/Stockholm (checks interval-start convention and DST)
loc = el.timestamp_utc.dt.tz_convert("Europe/Stockholm").dt.strftime("%Y-%m-%dT%H:%M:%S")
qc["local_mismatch"] = int((loc != el.timestamp_local).sum())

# Keep only settled data: last hour where every zone has real consumption, then drop one more day
# (the most recent day is provisional; on 11 Dec 2026 SE1 showed 3000 MW at 2026-12-09 22:00 UTC).
ok = el[el.total_mwh < -100].groupby("timestamp_utc").bidding_area.nunique()
last_full = ok[ok == 4].index.max()
cutoff = (last_full - pd.Timedelta(hours=24)).tz_convert("Europe/Stockholm").normalize().tz_convert("UTC") - pd.Timedelta(hours=1)
qc["cutoff"] = cutoff
el = el[el.timestamp_utc <= cutoff].copy()
el["demand_mw"] = -el.total_mwh             # MWh in one hour = mean MW over that hour
qc["zero_rows"] = el[el.total_mwh == 0].groupby("bidding_area").timestamp_utc.agg(["count", "min", "max"])
qc["positive_total"] = int((el.total_mwh > 0).sum())
el.loc[el.total_mwh >= 0, "demand_mw"] = np.nan   # zeros = not yet settled at fetch time

# ---------- full grid ----------
start, end = el.timestamp_utc.min(), el.timestamp_utc.max()
grid = pd.MultiIndex.from_product([sorted(el.bidding_area.unique()), pd.date_range(start, end, freq="h")],
                                  names=["bidding_area", "timestamp_utc"]).to_frame(index=False)
p = grid.merge(el[["bidding_area", "timestamp_utc", "demand_mw", "metered_mwh", "profiled_mwh"]], how="left")
qc["grid_hours"] = len(grid) // 4
qc["missing_hours_el"] = p.groupby("bidding_area").demand_mw.apply(lambda s: int(s.isna().sum()))

p = p.merge(tp[["bidding_area", "timestamp_utc", "temperature_c", "quality"]], how="left")
qc["missing_temp_raw"] = p.groupby("bidding_area").temperature_c.apply(lambda s: int(s.isna().sum()))
p["temp_imputed"] = p.temperature_c.isna().astype(int)
p["temperature_c"] = p.groupby("bidding_area").temperature_c.transform(lambda s: s.interpolate(limit=3, limit_area="inside"))
p.loc[p.temperature_c.isna(), "temp_imputed"] = 0
qc["missing_temp_after"] = p.groupby("bidding_area").temperature_c.apply(lambda s: int(s.isna().sum()))

# ---------- calendar (local time) ----------
lt = p.timestamp_utc.dt.tz_convert("Europe/Stockholm")
p["timestamp_local"] = lt.dt.strftime("%Y-%m-%d %H:%M%z")
p["date_local"] = lt.dt.date
p["hour"] = lt.dt.hour; p["day_of_week"] = lt.dt.dayofweek; p["month"] = lt.dt.month
p["is_weekend"] = (p.day_of_week >= 5).astype(int)
hol = swedish_holidays(range(2017, 2028))
p["holiday_name"] = p.date_local.map(hol)
p["is_holiday"] = p.holiday_name.notna().astype(int)
p["is_dst"] = (lt.dt.strftime("%z") == "+0200").astype(int)
hours_per_day = p[p.bidding_area == "SE1"].groupby("date_local").size()
qc["dst_days"] = hours_per_day[hours_per_day != 24]
qc["is_15min_era"] = "from 2025-10-01 (hourly values are sums of four 15-minute periods)"
p["settlement_resolution"] = np.where(lt >= pd.Timestamp("2025-10-01", tz="Europe/Stockholm"), "15min->hour", "hour")

# ---------- weather features ----------
p["heating_degree_hours"] = (HDD_BASE - p.temperature_c).clip(lower=0)
dmean = p.groupby(["bidding_area", "date_local"]).temperature_c.transform("mean")
p["heating_degree_days"] = (HDD_BASE - dmean).clip(lower=0)

# ---------- lags (on the UTC grid, so DST never shifts them) ----------
g = p.groupby("bidding_area").demand_mw
for L in (24, 48, 168):
    p[f"lag_{L}"] = g.shift(L)

# ---------- range checks ----------
desc = p.groupby("bidding_area").demand_mw.describe(percentiles=[.001, .5, .999]).round(0)
z = p.groupby("bidding_area").demand_mw.transform(lambda s: (s - s.rolling(168, center=True, min_periods=48).median()).abs()
                                                  / s.rolling(168, center=True, min_periods=48).std())
qc["spikes"] = p.loc[z > 6, ["bidding_area", "timestamp_utc", "demand_mw"]]
tq = p.groupby("bidding_area").temperature_c.describe().round(1)

cols = ["timestamp_utc", "timestamp_local", "bidding_area", "demand_mw", "metered_mwh", "profiled_mwh",
        "temperature_c", "temp_imputed", "hour", "day_of_week", "month", "is_weekend", "is_holiday", "holiday_name",
        "is_dst", "heating_degree_hours", "heating_degree_days", "lag_24", "lag_48", "lag_168", "settlement_resolution"]
p[cols].to_csv(OUT / "panel_hourly.csv.gz", index=False, float_format="%.3f")

# ---------- report ----------
L = ["# Data quality: hourly panel (built 11 Dec 2026)", "",
     f"Coverage: {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC, {qc['grid_hours']:,} hours × 4 zones. Cut at the last full settled local day; later hours were zero or provisional at fetch time.", "",
     "## Sources", "- eSett Open Data EXP15/Aggregate, hourly, one MBA per request; demand_mw = −total MWh.",
     "- SMHI parameter 1 (hourly air temperature, UTC): " + "; ".join(f"{k} {v}" for k, v in STATIONS.items()), "",
     "## Checks", f"- Duplicates: electricity {qc['el_dupes']}, temperature {qc['tp_dupes']} (dropped).",
     f"- eSett local timestamp vs UTC→Europe/Stockholm mismatches: {qc['local_mismatch']} (0 = timestamps mark the start of the hour, DST handled).",
     f"- Positive (net production) totals: {qc['positive_total']}.",
     "- Zero rows (not yet settled, set to missing):", "", qc["zero_rows"].to_markdown(), "",
     "- Missing demand hours after that:", "", qc["missing_hours_el"].to_frame("missing").to_markdown(), "",
     "- Temperature missing before / after interpolating gaps of up to 3 hours:", "",
     pd.DataFrame({"before": qc["missing_temp_raw"], "after": qc["missing_temp_after"]}).to_markdown(), "",
     f"- Local days that are not 24 hours long (DST): {len(qc['dst_days'])} — "
     + ", ".join(f"{d} ({n} h)" for d, n in qc["dst_days"].items()), "",
     f"- 15-minute settlement: {qc['is_15min_era']}. Column `settlement_resolution` marks it; nothing is mixed.", "",
     "## Demand (MW)", "", desc.to_markdown(), "", "## Temperature (°C)", "", tq.to_markdown(), "",
     f"## Spikes (>6 rolling SDs from the weekly median): {len(qc['spikes'])}", "",
     qc["spikes"].head(30).to_markdown(index=False) if len(qc["spikes"]) else "None.", "",
     "## Notes", "- lag_24 is NOT available for most hours in a real day-ahead forecast (issued ~12:00 the day before); use lag_48/lag_168 there.",
     "- is_holiday includes de facto non-working eves (Midsommarafton, Julafton, Nyårsafton).",
     "- One station per zone; population-weighted temperature is a later improvement."]
(REP / "data_quality_hourly.md").write_text("\n".join(L))
print("\n".join(L))
