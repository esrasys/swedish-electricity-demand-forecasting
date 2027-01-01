# Forecasting Swedish electricity demand with periodic regression

**Can a transparent seasonal model with 16 parameters forecast as well as gradient boosting?**
On Swedish electricity demand, almost: out of sample it scores 3.7% MAPE against 3.6% for LightGBM.

This project carries the method from my MSc thesis in statistics (Ankara University, 2014) over to an
energy problem. The thesis was *Panel Time-Series Modelling for Regional Rainfall: the Case of Turkey*.
It modelled 40 years of monthly rainfall for 82 provinces with Fourier (sine/cosine) regression,
chose the number of harmonics with nested F-tests and AIC, and then regrouped the provinces by
their seasonal behaviour. Here the regions are Sweden's four electricity bidding zones and the
series is daily electricity consumption.

## Data

| Source | Content | Period |
|---|---|---|
| [eSett Open Data](https://opendata.esett.com/consumption), API `EXP15/Aggregate` | Daily consumption (metered + profiled) per bidding zone SE1–SE4 | May 2017 – Dec 2026 |
| [SMHI Open Data](https://opendata.smhi.se/apidocs/metobs), parameter 2 | Daily mean air temperature: Luleå (SE1), Sundsvall (SE2), Stockholm (SE3), Malmö (SE4) | 2017 – Dec 2026 |

The panel has 14,012 zone-days. Twelve duplicate days were removed (the API's end date is inclusive).
Temperature gaps of up to five days were interpolated. Sources: eSett Oy; SMHI (CC BY 4.0).

**Hourly data (Dec 2026):** an hourly panel for SE1–SE4 (336,772 rows, May 2017 – Dec 2026) is described column by column in the [data dictionary](data/README.md).

## Part A – The MSc method: how many harmonics, and which zones belong together?

The model is log monthly mean demand with year fixed effects, plus K annual harmonics. Each K is
tested against the full twelve-month-means model.

| Zone | Harmonics needed (F-test, 5%) | Best by AIC |
|---|---|---|
| SE1 (north) | 3 | K = 4 |
| SE2 | 1 | K = 1 |
| SE3 (Stockholm) | 5 | month means |
| SE4 (Malmö) | 4 | K = 5 |

![Seasonal profiles](reports/figures/a1_seasonal_profiles.png)

- **The seasonal swing is large.** Demand is 20–27% above the yearly average in January and 19–29%
  below it in July.
- **Three zones share one shape, and one does not.** A poolability F-test rejects a common seasonal
  shape for all four zones (F = 8.9, p < 0.001). Pairwise, SE2, SE3 and SE4 cannot be told apart
  (p = 0.25 to 0.88). SE1 differs from each of them (p < 0.001): its summer trough is shallower and
  ends earlier. This is the thesis "regrouping" step: SE2–SE4 form one seasonal region and SE1 is
  its own. A likely reason is that heavy industry in the north makes up a larger share of demand
  than heating does.
- **SE3 needs more harmonics.** A smooth wave can't capture the sharp July dip during the Swedish
  industrial holiday.

## Part B – Does it forecast? Rolling out-of-sample backtest

- **Test period:** every month from January 2025 to November 2026, 23 months × 4 zones.
- **Refitting:** each model is refitted at the start of the month on the previous 3 years only,
  then forecasts every day of that month (horizons of 1–31 days).
- **Temperature:** the observed temperature is used, as if the weather forecast were perfect.
  Errors in real operations would be somewhat higher.

| Model | MAPE, all zones | SE1 | SE2 | SE3 | SE4 |
|---|---|---|---|---|---|
| Seasonal naive (same weekday, last year) | 6.29% | 7.05 | 6.60 | 5.58 | 5.93 |
| Fourier + weekday + holidays (MSc method) | 5.39% | 5.76 | 5.14 | 5.33 | 5.32 |
| **Fourier + heating degree days** | **3.69%** | **4.31** | **3.59** | 3.41 | 3.46 |
| LightGBM (same inputs) | **3.61%** | 4.52 | 3.82 | **2.90** | **3.22** |

![Out-of-sample error](reports/figures/b1_mape_by_zone.png)
![SE3 winter](reports/figures/b2_se3_winter.png)

**What I take from this:**
- **Temperature matters most.** Adding heating degree days cuts the error of the periodic model by
  about a third. Seasonality alone can't tell a mild January from a cold one.
- **The simple model holds its own.** The periodic regression is within 0.1 percentage points of
  LightGBM overall and is better in SE1 and SE2. It has 16 interpretable coefficients, so a
  planner can read off how many GWh one degree of cold adds.
- **LightGBM wins in SE3 and SE4.** These are the large southern zones, where very cold days push
  demand up more steeply than a quadratic term in degree days can follow.

## Part C – Should the zones learn from each other? Pooled panel models

The test reuses Part B's backtest. A pooled model shares the seasonal waves, weekday and holiday
effects across zones, while each zone keeps its own level and temperature response.

| Model | MAPE, all zones |
|---|---|
| Separate Fourier + temperature per zone (Part B) | 3.69% |
| Pooled, all four zones | 4.09% |
| Pooled by the Part A groups (SE2–SE4 together, SE1 alone) | 3.82% |
| LightGBM per zone | 3.61% |
| LightGBM, one global model on raw GWh | 3.66% |
| **LightGBM, one global model on demand scaled by each zone's level** | **3.39%** |

- **Pooling the linear model hurts.** The Part A grouping recovers most of the loss, which confirms
  that SE1 really is different.
- **The zones react very differently to cold.** At 0 °C, one degree colder raises demand by 0.75%
  in SE1, 1.2% in SE2, 1.8% in SE3 and 2.6% in SE4. Shared temperature slopes would be wrong.
- **A global model done right is the best model overall.** The first version of the global LightGBM
  was fed raw GWh, so zones of very different size looked like different problems. Dividing each
  zone's demand by its own average level is standard practice for global models (see Related work).
  It cut the error to 3.39%, the lowest of all models, and it helps in every zone.

**Where pooling pays off: a cold start.** Each of SE2–SE4 in turn is treated as a "new" zone with
only a few months of history, next to neighbours that have 3 years.

![Cold start](reports/figures/c2_cold_start.png)

| History of the new zone | Own data only (Fourier, 1 harmonic) | Own data only (LightGBM) | Pooled Fourier with neighbours | Global LightGBM, raw | **Global LightGBM, scaled** |
|---|---|---|---|---|---|
| 3 months | 7.58% | 7.83% | 4.67% | 10.94% | **3.73%** |
| 6 months | 4.71% | 8.41% | 4.18% | 7.50% | **3.67%** |
| 12 months | 3.54% | 3.57% | 3.82% | 3.77% | **3.26%** |

- **Borrowing from neighbours pays off most with little data.** With 3 months of history, the pooled
  Fourier model cuts the error by 38% (7.58% → 4.67%) and the scaled global LightGBM by 51%
  (→ 3.73%), already close to what a zone with 3 years of its own data achieves (3.5%).
- **Scaling is what makes the global model work.** On raw GWh, trees can't place a new zone at its
  own level, so the raw global model is the worst option at 3 months (10.94%). Each zone is scaled by
  its mean over the months the new zone has existed, a window that all zones share.
- **The linear pooled model stops helping after a year; the global LightGBM doesn't.** At 12 months,
  the scaled global model (3.26%) still beats the zone's own models.

Note: with very short windows, some terms (for example heating degree days in summer) are constant,
so the own-history regression is rank-deficient. statsmodels then uses a pseudo-inverse and reports
a warning.

## Part D – How sure is the forecast? 90% prediction intervals

The setup is Part B's backtest with the Fourier + temperature point forecast. Six ways to draw a
90% interval are scored on coverage (should be 90%), average width, and the interval (Winkler)
score, which rewards narrow intervals and penalises misses (lower is better).

| Method | Coverage | Width (% of demand) | Interval score |
|---|---|---|---|
| Textbook regression interval | 89.8% | 15.0 | 20.20 |
| Split conformal (calibrated on the last 365 days) | 90.6% | 16.3 | 20.73 |
| Conformal by season (Oct–Mar vs Apr–Sep) | 90.3% | 16.0 | 20.63 |
| **Conformal by temperature band** (cold / mild / warm days) | 91.5% | 16.0 | **20.10** |
| LightGBM quantile regression (5% and 95%) | **71.2%** | 10.1 | 24.11 |
| Conformalized LightGBM quantiles (CQR) | 92.1% | 17.5 | 21.26 |

![Coverage by temperature](reports/figures/d1_coverage_by_temperature.png)

- **The textbook interval keeps its promise on average** (89.8%). This regression is honest about its
  own uncertainty.
- **LightGBM quantiles are badly overconfident.** A "90%" interval caught only 71% of days. The trees
  fit the training data closely, so the quantiles learned in-sample are too narrow out of sample.
- **Conformalizing the quantiles (CQR) restores average coverage, but not on extreme days.** CQR
  lifts coverage to 92%, as the literature predicts. It widens the band by the same amount on every
  day, though, so cold days are still under-covered (83%) and warm days over-covered (97%). Its
  interval score (21.26) is worse than the simple temperature-band conformal (20.10).
- **The average hides the weak spots.** The textbook interval covers 92% of mild days, but only 87%
  of the coldest and 85% of the warmest. Calibrating separately for cold, mild and warm days lifts
  those to 89% and 92%. The intervals get about one percentage point wider on average, and the
  interval score is the best of the six.
- **Misses come in streaks.** 285 missed zone-days came in 152 runs, and 46% of missed days were in
  runs of three days or more. Weather regimes last for days, so a planner should expect misses to
  arrive together.

![SE3 intervals](reports/figures/d2_se3_intervals.png)

## Part E – From bidding zones to cities (yearly, 17 municipalities)

Sweden has no open daily electricity data per city: eSett publishes consumption per bidding zone,
and per grid area only to market participants. The open city source is yearly: SCB/Energimyndigheten
table TAB3654 (final electricity use per municipality and consumer category, 2009–2024), with
population from SCB TAB638 and heating degree days (base 17 °C) from SMHI monthly temperatures at
one station per city. Script: `src/part_e_cities_yearly.py`; data in `data/raw/cities/`
(downloaded 10 Dec 2026; some sector cells are confidential and blank).

![Use per resident and sector mix](reports/figures/e1_city_use_and_mix.png)

- **A few factories decide the per-resident numbers.** Kiruna uses 78.5 MWh per resident (81% industry,
  the iron-ore mine) and Sundsvall 36.6 MWh. The big service cities use 6–8 MWh.
  Sundsvall's industrial use fell by about 1.2 TWh in 2021, when SCA closed the Ortviken paper machines.
- **Houses, not flats, carry the heating load.** Flats are mostly on district heating. In Stockholm,
  flats use more electricity than houses; in Örebro and Jönköping, houses take a quarter of all use.

![Heating sensitivity](reports/figures/e2_heating_sensitivity.png)

- **House electricity rises 1–2% per 100 extra degree days in most cities.** A cold year like 2010
  (about 1,000 degree days above the 2009–2024 average) therefore adds roughly 10–20%. Stockholm's 4% is an outlier with
  a wide interval; houses are a small, mixed group there.

![Crisis gap](reports/figures/e3_crisis_gap.png)

- **The 2022 price shock left a lasting gap.** After adjusting for weather, house electricity in
  2023–2024 sat 4–16% below the pre-crisis trend in most cities. The largest gaps are in inland
  SE3 cities with many houses (Jönköping, Örebro); the smallest in Stockholm. Lund's +12% in 2022 is
  a data break, not a real rise.

![City groups](reports/figures/e4_city_dendrogram.png)

- **The thesis regrouping step finds four city types:** service cities (Stockholm, Göteborg, Malmö,
  Uppsala, Lund, Helsingborg), inland house-heavy cities (Örebro, Västerås, Linköping, Jönköping),
  heavy-industry towns (Kiruna, Sundsvall, Skellefteå) and mixed northern/industrial cities
  (Luleå, Umeå, Gävle, Norrköping).

Limits: yearly data only (no seasonality); confidential cells remove Kiruna, Luleå and Umeå from
the weather model; one weather station per city; consumer categories are reclassified now and then,
so year-on-year jumps over 35% are listed in `reports/e_summary.txt`.

## Study 1 – Which grid areas behave alike? Clustering demand profiles (Dec 2025 – Nov 2026)

**What is clustered.** Clustering only SE1–SE4 would mean grouping four objects, which is not credible. Instead the unit is the
Swedish **distribution metering grid area** (MGA). eSett publishes an hourly *load profile* for each one: the consumption of
customers settled by profile (mostly households and small businesses). It is not the grid area's total demand, so large
industry is excluded by construction. 244 of 276 distribution MGAs have data; **171 are kept** after excluding areas with
under 95% coverage, a mean below 0.5 MW, or a structural break (demand doubling or halving between two adjacent 14-day
windows: 25 areas, where customers were evidently moved out of profile settlement during 2026).

**Method (PhD workflow).** Ten scale-free profile features per area (variability, winter/summer ratio, peak-to-average,
weekday/weekend ratio, intraday amplitude, night/morning/evening shares of the daily profile, temperature correlation and
temperature slope in % of mean per °C) → log-transform ratios → standardise → correlation matrix and VIF (features removed
one at a time until all VIF ≤ 5; six remain) → Ward hierarchical clustering and K-means (100 starts) for k = 2…8 →
silhouette, Calinski–Harabasz and Dunn indices, and the adjusted Rand index between methods → interpretation on the
original scale. Absolute size is deliberately **not** a feature; adding it changes the partition substantially (ARI 0.11).

**Result.** The data support **two groups**: k = 2 has the highest Calinski–Harabasz value and near-best silhouette; k = 3
only splits off three outliers (Umeå, Borgholm, Almnäs). The structure is real but modest (silhouette 0.31, Ward–K-means
ARI 0.50), so the profiles are better described as a continuum with two poles than as sharply separated types.

| | Cluster 1 (67 areas) | Cluster 2 (104 areas) |
|---|---|---|
| Largest members | Södertälje, Luleå, Jönköping, Helsingborg, Uppsala, Linköping | Jämtlandsbygden, Sjuhärad, Dalsland, Vätterbygden, Gotland, Falun |
| Intraday amplitude (median) | 0.37 | 0.23 |
| Night level ÷ mean / evening level ÷ mean | 0.85 / 1.18 | 0.92 / 1.12 |
| Winter ÷ summer demand | 2.35 | 2.85 |
| Temperature slope, % of mean per °C below 17 °C | 4.7% | 5.9% |
| Weekday ÷ weekend | 0.99 | 0.98 |

*Cluster 1, "town profile":* a pronounced evening peak and a deep night trough, with less seasonal contrast.
*Cluster 2, "heating-dominated profile":* a flatter day, stronger winter peak and higher temperature sensitivity.
Both clusters contain areas from all four bidding zones, so **the variation within a zone is larger than the variation between
zones**, which is exactly why zone-level clustering would mislead. A plausible explanation, to be tested rather than assumed,
is the heating mix: towns rely more on district heating, while rural areas use more direct electric heating and heat pumps
(testable with SCB data on heating by municipality). Weekday/weekend ratios are close to 1 in both groups, as expected for household-dominated load.

**Limitations.** One weather station per bidding zone, so within-zone climate differences partly show up in the temperature
features; one year of data; profile-settled customers only. Full output: [`reports/study1_clustering_k2.md`](reports/study1_clustering_k2.md);
figures `reports/figures/s1_1` … `s1_5`; script `src/study1_profile_clustering.py`.

![Cluster profiles](reports/figures/s1_4_cluster_profiles.png)

## Related work: how the results compare with the literature

- **Accuracy.** A regression benchmark for daily load in New England reached 2.1% MAPE
  ([Jun & Ergün 2011](https://ideas.repec.org/a/eme/mrrpps/v34y2011i7p810-820.html)). Our 3.7% is
  for horizons up to 31 days without recent-load inputs, so a somewhat higher error is expected.
  An interpretable model also beat LightGBM (4.6% vs 6.7% MAPE) on Tokyo Electric Power data
  ([arXiv 2006.01002](https://arxiv.org/pdf/2006.01002)).
- **Regression with temperature and calendar effects is the field's standard benchmark.** Tao Hong's
  "vanilla" model was the benchmark in GEFCom2012, 2014 and 2017
  ([overview](https://arxiv.org/pdf/2501.10637)).
- **Observed vs forecast temperature.** Most academic studies use observed ("ex-post") weather, as we
  do; operations use forecasts ([Li, UNC Charlotte](https://ninercommons.charlotte.edu/record/2203/files/Li_uncc_0694D_13259.pdf)).
- **17 °C heating base.** This is SMHI's standard balance temperature for degree days
  ([SMHI](https://www.smhi.se/professionella-tjanster/hallbara-stader/smhi-energi-index-och-graddagar---normalarskorrigering-varme)).
- **2022 demand drop.** Energiforsk estimated a 4.8–6.7% fall in southern Sweden in 2022
  ([report](https://energiforsk.se/media/31587/lowering-prices-in-a-hurry.pdf)). In our data, SE3 + SE4
  fell 6.8%.
- **Global vs local models.** For groups of similar series, one shared ("global") model tends to beat
  separate ("local") ones ([Montero-Manso & Hyndman 2021](https://arxiv.org/abs/2008.00444)). With
  scaling, our global LightGBM agrees with this. Borrowing from similar units for new consumers with
  little history is the classic cold-start fix
  ([review](https://arxiv.org/pdf/2106.00006)).
- **Prediction intervals.** Quantile regression tends to under-cover, and conformalized quantile
  regression restores average coverage ([Feldman et al.](https://arxiv.org/pdf/2106.00394)). Split
  conformal uses one global quantile and adapts poorly when the error spread changes
  ([LoBoost](https://arxiv.org/html/2602.22432v1)). Both match what we saw.

## Next steps
- Population-weighted temperature (several stations per zone) and lagged temperature (cold
  buildings stay cold after a cold spell).
- Use real SMHI weather forecasts instead of observed temperature.
- Add a model for the regression errors (ARIMA terms) so short horizons can use the most recent days.

## Run it

```bash
pip install -r requirements.txt
python src/fetch_data.py            # downloads the raw data (optional: it is already in data/raw)
python src/build_panel.py           # cleaning and daily panel
python src/part_a_seasonal_model.py # harmonics, F-tests, poolability, figures
python src/part_b_forecast_backtest.py  # rolling backtest (about 30 seconds)
python src/part_c_panel_models.py      # pooled panel models and cold start (about 1 minute)
python src/part_d_intervals.py         # 90% prediction intervals (about 40 seconds)
python src/build_hourly_panel.py       # hourly panel + data-quality report
python src/study1_profile_clustering.py  # Study 1: grid-area profile clustering (k = 2 by default)
```

Esra Ugurca, PhD (Statistics) · [LinkedIn](https://linkedin.com/in/f-esra-ugurca-60588938) · [GitHub](https://github.com/esrasys)

## Contributors

- **Esra Ugurca:** research question, statistical method (from my MSc and PhD theses), interpretation and responsibility for the results
- **Claude (Anthropic, AI assistant):** help with code, analysis and documentation
