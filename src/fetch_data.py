"""Download the raw data again from the two open APIs (no key needed).

  eSett Open Data  - https://api.opendata.esett.com  (EXP15 aggregated consumption, daily)
  SMHI Open Data   - https://opendata-download-metobs.smhi.se  (parameter 2: daily mean air temperature)

Writes data/raw/esett_consumption_daily_SE1-SE4.csv and data/raw/smhi_temperature_daily_SE1-SE4.csv.
"""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

ESETT = "https://api.opendata.esett.com/EXP15/Aggregate"
MBA = {"SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N",
       "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J"}
SMHI = "https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/2/station/{id}/period/{period}/data.{ext}"
STATION = {"SE1": 162860, "SE2": 127310, "SE3": 98230, "SE4": 52350}
START = date(2017, 5, 1)


def fetch_consumption(end: date) -> pd.DataFrame:
    rows = []
    for zone, code in MBA.items():
        for year in range(START.year, end.year + 1):
            s = max(START, date(year, 1, 1))
            e = min(end, date(year, 12, 31))          # the API's end date is inclusive
            r = requests.get(ESETT, params={"start": f"{s}T00:00:00.000Z", "end": f"{e}T00:00:00.000Z",
                                            "mba": code, "resolution": "day"}, timeout=60)
            r.raise_for_status()
            for d in r.json():
                rows.append(dict(date=d["timestamp"][:10], zone=zone, total_mwh=-d["total"],
                                 metered_mwh=-d["metered"], profiled_mwh=-d["profiled"],
                                 flex_mwh=-d["flex"]))
    return pd.DataFrame(rows).drop_duplicates(["date", "zone"])


def fetch_temperature() -> pd.DataFrame:
    rows = []
    for zone, sid in STATION.items():
        values = {}
        csv = requests.get(SMHI.format(id=sid, period="corrected-archive", ext="csv"), timeout=120).text
        for line in csv.splitlines():
            p = line.split(";")
            if len(p) >= 4 and len(p[2]) == 10 and p[2][4] == "-":
                values[p[2]] = float(p[3])
        latest = requests.get(SMHI.format(id=sid, period="latest-months", ext="json"), timeout=60).json()
        for v in latest.get("value", []):
            values[v["ref"]] = float(v["value"])     # newer values override the archive
        rows += [dict(date=d, zone=zone, temp_c=t) for d, t in values.items() if d >= "2017-01-01"]
    return pd.DataFrame(rows).sort_values(["date", "zone"])


if __name__ == "__main__":
    end = date.today() - timedelta(days=1)
    fetch_consumption(end).to_csv(RAW / "esett_consumption_daily_SE1-SE4.csv", index=False)
    fetch_temperature().to_csv(RAW / "smhi_temperature_daily_SE1-SE4.csv", index=False)
    print("Saved raw data to", RAW)
