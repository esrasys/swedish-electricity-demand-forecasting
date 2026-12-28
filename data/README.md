# Data dictionary

This folder holds the raw downloads (`raw/`) and the analysis tables built from them (`processed/`).
This page describes the **hourly** data used for the three-study blueprint (clustering, panel model, probabilistic forecasting).
The daily data used in Parts A–D is described in the main README.

| File | Built by | Rows | Period |
|---|---|---|---|
| `raw/esett_consumption_hourly_SE1-SE4.csv` | downloaded 11 Dec 2026 | 337,060 | 30 Apr 2017 22:00 UTC – 10 Dec 2026 22:00 UTC |
| `raw/smhi_temperature_hourly_SE1-SE4.csv` | downloaded 11 Dec 2026 | 338,008 | 1 Apr 2017 – 11 Dec 2026 |
| `processed/panel_hourly.csv.gz` | `src/build_hourly_panel.py` | 336,772 | 30 Apr 2017 22:00 UTC – 7 Dec 2026 22:00 UTC |
| `../reports/data_quality_hourly.md` | `src/build_hourly_panel.py` | – | data-quality checks |
| `raw/esett_loadprofile_hourly_mga_2025-12_2026-11.csv` | downloaded 11 Dec 2026 | 8,759 hours × 244 grid areas | 30 Nov 2025 23:00 UTC – 30 Nov 2026 21:00 UTC |
| `raw/esett_mga_metadata_SE.csv` | downloaded 11 Dec 2026 | 276 | list of Swedish distribution grid areas |
| `processed/study1_mga_features.csv` | `src/study1_profile_clustering.py` | 171 | profile features and cluster labels |

The raw files were fetched through a web browser because the analysis environment cannot reach the APIs directly.
To refresh them, call the same API endpoints described below and run `python3 src/build_hourly_panel.py`.

## 1. Sources

### eSett Open Data – consumption
- **What:** settled electricity consumption per Swedish bidding area, from the Nordic imbalance settlement (eSett Oy).
- **Endpoint:** `https://api.opendata.esett.com/EXP15/Aggregate?start=…&end=…&resolution=hour&mba=<EIC>`, one area per request
  (asking for several areas in one request returns their sum).
- **Area codes (EIC):** SE1 `10Y1001A1001A44P`, SE2 `10Y1001A1001A45N`, SE3 `10Y1001A1001A46L`, SE4 `10Y1001A1001A47J`.
- **Units:** MWh per hour. **Consumption is negative** in eSett's sign convention.
- **Time:** queries are in UTC; eSett returns both a UTC and a local (CET/CEST) timestamp, each marking the **start** of the hour.
- **15-minute settlement:** from 1 Oct 2025 settlement is in 15-minute periods; the API's hourly values are the sum of four periods.
- **Caveat:** this is *settled market consumption*. It can differ from the grid operator's "total load" (for example ENTSO-E)
  because grid losses and power plants' own use are defined differently. The latest days are provisional and can be revised.

### SMHI Open Data – temperature
- **What:** air temperature, hourly observation (SMHI meteorological observations, parameter 1), 2 m above ground.
- **Endpoint:** `https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/1/station/<id>/period/<period>/data.<csv|json>`,
  periods `corrected-archive` (quality-controlled history) and `latest-months` (recent, less checked).
- **Stations (one per area, the largest city):**

| Area | Station | SMHI id |
|---|---|---|
| SE1 | Luleå-Kallax Flygplats | 162860 |
| SE2 | Sundsvall-Timrå Flygplats | 127310 |
| SE3 | Stockholm-Observatoriekullen A | 98230 |
| SE4 | Malmö A | 52350 |

- **Units:** °C, a single reading **at** the timestamp (UTC).
- **Licence:** CC BY 4.0, credit SMHI.

## 2. Raw files

### `raw/esett_consumption_hourly_SE1-SE4.csv`

| Column | Type | Unit | Description |
|---|---|---|---|
| `timestamp_utc` | datetime (ISO, `Z`) | UTC | Start of the hour |
| `timestamp_local` | datetime | CET/CEST | Same hour on the Swedish clock (no offset in the string) |
| `bidding_area` | text | – | SE1, SE2, SE3, SE4 |
| `total_mwh` | float | MWh, negative | Total consumption = metered + profiled + flex |
| `metered_mwh` | float | MWh, negative | Sites settled on their own hourly meter readings (mostly larger customers and businesses) |
| `profiled_mwh` | float | MWh, negative | Sites settled with a standard load profile instead of their own hourly readings (mostly small customers) |
| `flex_mwh` | float | MWh | Flexible consumption; 0 in every row of this download |

### `raw/smhi_temperature_hourly_SE1-SE4.csv`

| Column | Type | Unit | Description |
|---|---|---|---|
| `timestamp_utc` | datetime (ISO, `Z`) | UTC | Time of the reading |
| `bidding_area` | text | – | Area the station represents |
| `station_id` | integer | – | SMHI station id (table above) |
| `temperature_c` | float | °C | Air temperature at 2 m |
| `quality` | text | – | SMHI flag: **G** = checked and approved (337,924 rows), **Y** = suspect or aggregated (84 rows) |
| `source` | text | – | `corrected-archive` (328,304 rows) or `latest-months` (9,704 rows) |

## 3. Analysis table: `processed/panel_hourly.csv.gz`

**One row per bidding area and UTC hour.** Key: (`timestamp_utc`, `bidding_area`).
4 areas × 84,193 hours = 336,772 rows. Every hour is present (complete UTC grid).

### Time and calendar

| Column | Type | Unit / values | Description |
|---|---|---|---|
| `timestamp_utc` | datetime | UTC | Start of the hour. Use this to join and sort. |
| `timestamp_local` | text | `YYYY-MM-DD HH:MM+0100/+0200` | Same moment on the Stockholm clock, with offset so the repeated October hour is unique |
| `bidding_area` | category | SE1–SE4 | SE1 north (Luleå) … SE4 south (Malmö) |
| `hour` | int | 0–23 | Local clock hour |
| `day_of_week` | int | 0–6 | 0 = Monday … 6 = Sunday (local) |
| `month` | int | 1–12 | Local month |
| `is_weekend` | 0/1 | – | 1 = Saturday or Sunday |
| `is_holiday` | 0/1 | – | 1 = Swedish public holiday **or** de facto day off (Midsommarafton, Julafton, Nyårsafton) |
| `holiday_name` | text | Swedish | e.g. `Midsommarafton`; empty on normal days |
| `is_dst` | 0/1 | – | 1 = summer time (CEST, UTC+2); 0 = standard time (CET, UTC+1) |
| `settlement_resolution` | text | `hour` / `15min->hour` | `15min->hour` from 1 Oct 2025: the value is the sum of four 15-minute periods |

### Electricity

| Column | Type | Unit | Description |
|---|---|---|---|
| `demand_mw` | float | MW | **Target.** Mean consumption over the hour = −(metered + profiled). MWh in one hour = mean MW. |
| `metered_mwh` | float | MWh, negative | As in the raw file (eSett sign kept) |
| `profiled_mwh` | float | MWh, negative | As in the raw file (eSett sign kept) |

Typical levels (median MW): SE1 ≈ 1,170, SE2 ≈ 1,700, SE3 ≈ 9,000, SE4 ≈ 2,470.

### Weather

| Column | Type | Unit | Description |
|---|---|---|---|
| `temperature_c` | float | °C | Station temperature at the start of the hour |
| `temp_imputed` | 0/1 | – | 1 = value filled by linear interpolation (gaps of at most 3 hours) |
| `heating_degree_hours` | float | °C·h | max(17 − `temperature_c`, 0) |
| `heating_degree_days` | float | °C·day | max(17 − mean temperature of the local day, 0), repeated on every hour of that day |

The heating base temperature is 17 °C, the same as in Part E.

### Lags

| Column | Type | Unit | Description |
|---|---|---|---|
| `lag_24` | float | MW | `demand_mw` 24 hours earlier, same area |
| `lag_48` | float | MW | 48 hours earlier |
| `lag_168` | float | MW | 168 hours (one week) earlier |

Lags are taken on the UTC grid, so the summer-time change never shifts them. They are empty in the first 24/48/168 hours.

## 4. Processing steps (`src/build_hourly_panel.py`)

1. Drop duplicate (area, hour) rows (none found).
2. Check that eSett's local timestamp equals UTC converted to Europe/Stockholm (0 mismatches → start-of-hour convention confirmed).
3. **Cut-off:** keep data up to the last full local day that is settled. At download, 10 Dec 2026 was still zero and the hour before
   it was provisional (SE1 showed 3,000 MW), so the panel ends with 7 Dec 2026.
4. Build a complete UTC hourly grid for every area and join demand and temperature.
5. Interpolate temperature gaps of up to 3 hours; longer gaps stay missing.
6. Add calendar features in local time, Swedish holidays (computed from the Easter date and fixed rules), degree hours/days and lags.

## 5. Data quality summary

| Check | Result |
|---|---|
| Duplicate rows | 0 |
| Missing demand hours | 0 |
| Negative / implausible demand | none after the cut-off; no spikes > 6 rolling SDs from the weekly median |
| Local vs UTC timestamps | 0 mismatches |
| DST days | 19 (23-hour days in March, 25-hour days in October), all handled |
| 15-minute era | from 1 Oct 2025, flagged in `settlement_resolution` |

Temperature still missing after interpolation:

| Area | Missing before | Missing after |
|---|---|---|
| SE1 | 331 | 43 |
| SE2 | 519 | 312 |
| SE3 | 18 | 1 |
| SE4 | 1,074 | 704 |

## 6. Things to keep in mind when modelling

- **Interval vs instant:** demand is an average over the hour (10:00–11:00); temperature is one reading at 10:00.
- **`heating_degree_days` looks ahead within the day.** Fine for explanatory models (Study 2). For forecasts (Study 3),
  use forecast or lagged temperature, or the backtest will look better than reality.
- **`lag_24` is not available in a real day-ahead forecast** (issued around 12:00 the day before, before that day's demand is known).
  Use `lag_48` and `lag_168` there.
- **Scale differs by area** (SE3 is about 8× SE1). Normalise by each area's level, or use percentage errors, when comparing areas
  or clustering load shapes.
- **One station per area.** A population-weighted temperature would represent each area better.

## 7. Grid-area load profiles (Study 1)

### `raw/esett_loadprofile_hourly_mga_2025-12_2026-11.csv`
- **Source:** eSett Open Data `EXP18/Aggregate?resolution=hour&mba=<EIC>&mga=<code>`, one request per grid area.
- **Layout:** wide. Column `timestamp_utc` (start of hour, UTC), then one column per grid-area code (e.g. `ALS` = Alingsås).
- **Values:** MWh per hour (= mean MW), **negative** = consumption, eSett sign kept. Empty = no value.
- **Meaning:** the *load profile* of the grid area: consumption of customers settled by profile rather than their own hourly readings
  (mostly households and small businesses). Not the grid area's total consumption. Underlying data is 15-minute; eSett sums to hours.
- **Coverage:** 244 of 276 Swedish distribution grid areas returned data. Some series cover only part of the year (areas merged or created)
  and some show abrupt level shifts during 2026 (customers moved out of profile settlement). Study 1 excludes both; see its report.

### `raw/esett_mga_metadata_SE.csv`

| Column | Description |
|---|---|
| `mga_code` | eSett grid-area code (column name in the wide file) |
| `mga_name` | Grid-area name, usually a town or region |
| `dso_name` | Distribution system operator |
| `bidding_area` | SE1–SE4 |
| `mga_type` | Always `DISTRIBUTION` here |
| `has_data` | 1 = load-profile data returned for the period, 0 = none |

### `processed/study1_mga_features.csv`
One row per kept grid area (171). Feature definitions are in `reports/study1_clustering_k2.md`. Absolute features (`mean_mw`, `sd_mw`,
`max_mw`, `temp_slope_mw`) are in MW; ratios are unitless; `temp_slope_pct` is % of mean demand per °C below 17 °C;
`cluster` is the K-means label used in the README, `cluster_ward` the Ward label, `outlier_z4` flags any standardised feature beyond ±4.

## 8. Credits

Consumption data: eSett Oy, eSett Open Data. Temperature data: SMHI Open Data (CC BY 4.0).
