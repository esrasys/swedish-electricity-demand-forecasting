"""Download the inputs for Part F that are not in the eSett/SMHI raw data.

1. Weather forecasts as they were issued about one day ahead, at the four SMHI station locations
   (Open-Meteo previous-runs API, variable temperature_2m_previous_day1, best-match model).
   -> data/raw/forecasts/openmeteo_temperature_forecast_SE1-SE4.csv
2. ENTSO-E Transparency Platform, per bidding zone: day-ahead total load forecast (A65/A01) and
   actual total load (A65/A16). Needs an API token in the file .entsoe_token (git-ignored).
   -> data/raw/forecasts/entsoe_load_SE1-SE4.csv

Usage:  python src/fetch_forecasts.py weather
        python src/fetch_forecasts.py entsoe
"""
from __future__ import annotations

import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "forecasts"
START, END = "2024-11-01", "2026-12-07"

STATIONS = {  # same locations as the SMHI stations used for observed temperature
    "SE1": (65.5436, 22.1120),  # Luleå-Kallax Flygplats
    "SE2": (62.5281, 17.4437),  # Sundsvall-Timrå Flygplats
    "SE3": (59.3417, 18.0549),  # Stockholm-Observatoriekullen
    "SE4": (55.5714, 13.0707),  # Malmö A
}
EIC = {"SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N",
       "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J"}


def fetch_weather() -> None:
    frames = []
    for zone, (lat, lon) in STATIONS.items():
        r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=120, params=dict(
            latitude=lat, longitude=lon, start_date=START, end_date=END, timezone="GMT",
            hourly="temperature_2m_previous_day1"))
        r.raise_for_status()
        h = r.json()["hourly"]
        frames.append(pd.DataFrame({"timestamp_utc": pd.to_datetime(h["time"], utc=True), "zone": zone,
                                    "temp_fc": h["temperature_2m_previous_day1"]}))
        print(zone, len(h["time"]), "hours")
        time.sleep(2)
    df = pd.concat(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "openmeteo_temperature_forecast_SE1-SE4.csv", index=False)
    print("missing:", df["temp_fc"].isna().groupby(df["zone"]).sum().to_dict())


def parse_entsoe(xml: str) -> pd.Series:
    """Parse an A65 GL_MarketDocument into an hourly MW series (UTC, start of hour).
    Handles PT15M and PT60M resolutions and curve type A03 (repeated values left out)."""
    root = ET.fromstring(xml)
    ns = {"n": root.tag.split("}")[0].strip("{")}
    vals = {}
    for period in root.iterfind(".//n:Period", ns):
        start = pd.Timestamp(period.find("n:timeInterval/n:start", ns).text)
        end = pd.Timestamp(period.find("n:timeInterval/n:end", ns).text)
        step = pd.Timedelta(period.find("n:resolution", ns).text.replace("PT", "").lower()
                            .replace("m", "min").replace("h", "h"))
        pts = {int(p.find("n:position", ns).text): float(p.find("n:quantity", ns).text)
               for p in period.iterfind("n:Point", ns)}
        n = int((end - start) / step)
        last = None
        for pos in range(1, n + 1):
            last = pts.get(pos, last)  # A03: a missing position repeats the previous value
            vals[start + (pos - 1) * step] = last
    s = pd.Series(vals).sort_index()
    return s.resample("h").mean()


def fetch_entsoe() -> None:
    token_file = ROOT / ".entsoe_token"
    token = token_file.read_text().strip()
    frames = []
    for zone, eic in EIC.items():
        for kind, proc in [("entsoe_forecast_mw", "A01"), ("entsoe_actual_mw", "A16")]:
            parts = []
            for a, b in zip(pd.date_range(START, END, freq="MS"),
                            list(pd.date_range(START, END, freq="MS"))[1:] + [pd.Timestamp(END)]):
                r = requests.get("https://web-api.tp.entsoe.eu/api", timeout=120, params=dict(
                    securityToken=token, documentType="A65", processType=proc,
                    outBiddingZone_Domain=eic, periodStart=a.strftime("%Y%m%d0000"),
                    periodEnd=b.strftime("%Y%m%d0000")))
                if r.status_code != 200 or "Acknowledgement" in r.text[:300]:
                    print(f"  {zone} {kind} {a:%Y-%m}: no data ({r.status_code})")
                    continue
                parts.append(parse_entsoe(r.text))
                time.sleep(0.3)
            s = pd.concat(parts)
            s = s[~s.index.duplicated()]
            frames.append(s.rename(kind).rename_axis("timestamp_utc").reset_index().assign(zone=zone))
            print(zone, kind, len(s))
    df = frames[0]
    out = pd.concat([f.set_index(["timestamp_utc", "zone"]) for f in frames], axis=0)
    df = out.groupby(level=[0, 1]).first().reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "entsoe_load_SE1-SE4.csv", index=False, float_format="%.1f")


if __name__ == "__main__":
    {"weather": fetch_weather, "entsoe": fetch_entsoe}[sys.argv[1]]()
