# Data quality: hourly panel (built 11 Dec 2026)

Coverage: 2017-04-30 22:00 to 2026-12-07 22:00 UTC, 84,193 hours × 4 zones. Cut at the last full settled local day; later hours were zero or provisional at fetch time.

## Sources
- eSett Open Data EXP15/Aggregate, hourly, one MBA per request; demand_mw = −total MWh.
- SMHI parameter 1 (hourly air temperature, UTC): SE1 Luleå-Kallax Flygplats (162860); SE2 Sundsvall-Timrå Flygplats (127310); SE3 Stockholm-Observatoriekullen A (98230); SE4 Malmö A (52350)

## Checks
- Duplicates: electricity 0, temperature 0 (dropped).
- eSett local timestamp vs UTC→Europe/Stockholm mismatches: 0 (0 = timestamps mark the start of the hour, DST handled).
- Positive (net production) totals: 0.
- Zero rows (not yet settled, set to missing):

| bidding_area   | count   | min   | max   |
|----------------|---------|-------|-------|

- Missing demand hours after that:

| bidding_area   |   missing |
|:---------------|----------:|
| SE1            |         0 |
| SE2            |         0 |
| SE3            |         0 |
| SE4            |         0 |

- Temperature missing before / after interpolating gaps of up to 3 hours:

| bidding_area   |   before |   after |
|:---------------|---------:|--------:|
| SE1            |      331 |      43 |
| SE2            |      519 |     312 |
| SE3            |       18 |       1 |
| SE4            |     1074 |     704 |

- Local days that are not 24 hours long (DST): 19 — 2017-10-29 (25 h), 2018-03-25 (23 h), 2018-10-28 (25 h), 2019-03-31 (23 h), 2019-10-27 (25 h), 2020-03-29 (23 h), 2020-10-25 (25 h), 2021-03-28 (23 h), 2021-10-31 (25 h), 2022-03-27 (23 h), 2022-10-30 (25 h), 2023-03-26 (23 h), 2023-10-29 (25 h), 2024-03-31 (23 h), 2024-10-27 (25 h), 2025-03-30 (23 h), 2025-10-26 (25 h), 2026-03-29 (23 h), 2026-10-25 (25 h)

- 15-minute settlement: from 2025-10-01 (hourly values are sums of four 15-minute periods). Column `settlement_resolution` marks it; nothing is mixed.

## Demand (MW)

| bidding_area   |   count |   mean |   std |   min |   0.1% |   50% |   99.9% |   max |
|:---------------|--------:|-------:|------:|------:|-------:|------:|--------:|------:|
| SE1            |   84193 |   1208 |   210 |   714 |    782 |  1172 |    1862 |  1989 |
| SE2            |   84193 |   1761 |   376 |   970 |   1055 |  1701 |    2868 |  3066 |
| SE3            |   84193 |   9302 |  2093 |  4801 |   5312 |  9016 |   15625 | 16688 |
| SE4            |   84193 |   2541 |   622 |  1285 |   1373 |  2465 |    4563 |  5063 |

## Temperature (°C)

| bidding_area   |   count |   mean |   std |   min |   25% |   50% |   75% |   max |
|:---------------|--------:|-------:|------:|------:|------:|------:|------:|------:|
| SE1            |   84150 |    3.7 |  10.5 | -36.4 |  -3   |   4.1 |  12.2 |  31.4 |
| SE2            |   83881 |    5.2 |   9.2 | -29.2 |  -1.1 |   5.2 |  12.5 |  29.8 |
| SE3            |   84192 |    8.9 |   8.1 | -14.2 |   2.7 |   8.5 |  15.1 |  34   |
| SE4            |   83489 |   10.2 |   7.2 | -13.8 |   4.7 |  10   |  15.7 |  34.6 |

## Spikes (>6 rolling SDs from the weekly median): 0

None.

## Notes
- lag_24 is NOT available for most hours in a real day-ahead forecast (issued ~12:00 the day before); use lag_48/lag_168 there.
- is_holiday includes de facto non-working eves (Midsommarafton, Julafton, Nyårsafton).
- One station per zone; population-weighted temperature is a later improvement.