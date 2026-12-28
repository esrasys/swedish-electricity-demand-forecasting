# Study 1 results: clustering Swedish grid areas by demand profile (k = 2)

## What was clustered
- **Unit:** distribution metering grid areas (MGAs). 244 of 276 Swedish distribution MGAs have load-profile data; 171 kept, 73 excluded (coverage < 95% of hours, mean < 0.5 MW, negative values, or a level shift: mean demand more than doubling or halving between two adjacent 14-day windows, which weather alone never causes).
- **Series:** eSett EXP18 hourly *load profile* = consumption of profile-settled customers in the grid area (mostly households and small businesses), MW. Not total grid-area demand, so large industry is excluded by construction.
- **Period:** 1 Dec 2025 – 30 Nov 2026 (one full year, all in the 15-minute settlement era, summed to hours).
- **Temperature:** the bidding area's SMHI station (Luleå, Sundsvall, Stockholm, Malmö). Within-area climate differences are not captured.

## Features (per grid area)
| Feature | Definition |
|---|---|
| mean_mw, sd_mw | Mean and SD of hourly demand (absolute; used for interpretation only) |
| cv | SD ÷ mean (normalised variability) |
| winter_summer_ratio | Mean Dec–Feb ÷ mean Jun–Aug |
| peak_to_average | 99th percentile hour ÷ mean |
| weekday_weekend_ratio | Mean non-holiday weekday ÷ mean Sat–Sun |
| intraday_amplitude | Max − min of the normalised mean 24-h profile |
| night/morning/evening_ratio | Normalised profile at 01–05, 07–09, 17–20 local time |
| temp_corr | Correlation of daily mean demand with daily mean temperature |
| temp_slope_mw / _pct | OLS slope of daily demand on heating degree days (17 °C), controlling for weekday and holidays; MW and % of mean per °C |

Ratios and cv are log-transformed, then all clustering features are standardised (z-scores). Absolute size is **not** a clustering feature.

## Correlations and multicollinearity

Figure: `reports/figures/s1_1_feature_correlation.png`.

VIF at each step (features with VIF > 5 removed one at a time):

- Step 1: cv 68.1, winter_summer_ratio 42.0, peak_to_average 19.6, weekday_weekend_ratio 1.6, intraday_amplitude 67.3, night_ratio 25.5, morning_ratio 4.6, evening_ratio 51.2, temp_corr 2.4, temp_slope_pct 5.7
- Step 2: winter_summer_ratio 19.0, peak_to_average 13.6, weekday_weekend_ratio 1.5, intraday_amplitude 66.5, night_ratio 24.8, morning_ratio 4.5, evening_ratio 51.0, temp_corr 2.0, temp_slope_pct 4.8
- Step 3: winter_summer_ratio 18.9, peak_to_average 13.6, weekday_weekend_ratio 1.5, night_ratio 17.7, morning_ratio 4.5, evening_ratio 20.2, temp_corr 1.7, temp_slope_pct 4.4
- Step 4: winter_summer_ratio 18.7, peak_to_average 13.5, weekday_weekend_ratio 1.5, night_ratio 3.8, morning_ratio 1.9, temp_corr 1.7, temp_slope_pct 3.4
- Step 5: peak_to_average 3.2, weekday_weekend_ratio 1.5, night_ratio 3.7, morning_ratio 1.9, temp_corr 1.2, temp_slope_pct 2.2

**Clustering features (6):** peak_to_average, weekday_weekend_ratio, night_ratio, morning_ratio, temp_corr, temp_slope_pct

Grid areas with any |z| > 4 (kept, flagged): 2 — Almnäs, Umeå

## Ward and K-means, k = 2…8

Figures: `s1_2_ward_dendrogram.png`, `s1_3_validity_indices.png`.

|   k |   silhouette_ward |   silhouette_kmeans |   CH_ward |   CH_kmeans |   dunn_ward |   dunn_kmeans |   ARI_ward_vs_kmeans |   smallest_cluster_ward |   smallest_cluster_kmeans |   kmeans_inertia |
|----:|------------------:|--------------------:|----------:|------------:|------------:|--------------:|---------------------:|------------------------:|--------------------------:|-----------------:|
|   2 |             0.287 |               0.314 |    74.855 |      81.284 |       0.036 |         0.052 |                0.498 |                      81 |                        67 |          692.79  |
|   3 |             0.292 |               0.324 |    59.004 |      64.692 |       0.043 |         0.066 |                0.514 |                       2 |                         3 |          579.615 |
|   4 |             0.253 |               0.232 |    57.502 |      64.841 |       0.043 |         0.037 |                0.482 |                       2 |                         3 |          473.945 |
|   5 |             0.268 |               0.218 |    53.274 |      59.219 |       0.043 |         0.048 |                0.279 |                       2 |                         3 |          422.752 |
|   6 |             0.223 |               0.244 |    51.564 |      58.222 |       0.043 |         0.052 |                0.619 |                       2 |                         3 |          371.161 |
|   7 |             0.224 |               0.248 |    50.483 |      56.986 |       0.057 |         0.08  |                0.536 |                       1 |                         1 |          332.593 |
|   8 |             0.195 |               0.242 |    50.47  |      57.247 |       0.057 |         0.112 |                0.627 |                       1 |                         1 |          296.663 |

## Final solution: k = 2 (K-means, clusters numbered by winter/summer ratio)

Agreement with Ward at the same k (rows K-means, columns Ward):

|   K-means |   1 |   2 |
|----------:|----:|----:|
|         1 |  66 |   1 |
|         2 |  24 |  80 |

Adjusted Rand index Ward vs K-means: 0.50.

### Cluster medians on the original scale

|   cluster |   n |   mean_mw |    cv |   winter_summer_ratio |   peak_to_average |   weekday_weekend_ratio |   intraday_amplitude |   night_ratio |   morning_ratio |   evening_ratio |   peak_hour |   temp_corr |   temp_slope_mw |   temp_slope_pct |
|----------:|----:|----------:|------:|----------------------:|------------------:|------------------------:|---------------------:|--------------:|----------------:|----------------:|------------:|------------:|----------------:|-----------------:|
|         1 |  67 |    11.738 | 0.391 |                 2.354 |             1.979 |                   0.991 |                0.365 |         0.847 |           0.977 |           1.183 |          18 |      -0.951 |           0.566 |            4.714 |
|         2 | 104 |     7.28  | 0.462 |                 2.845 |             2.226 |                   0.975 |                0.227 |         0.92  |           1.002 |           1.115 |          18 |      -0.948 |           0.404 |            5.903 |

### Bidding-area mix

|   cluster |   SE1 |   SE2 |   SE3 |   SE4 |
|----------:|------:|------:|------:|------:|
|         1 |     4 |     3 |    42 |    18 |
|         2 |     6 |    11 |    66 |    21 |

### Largest grid areas in each cluster

|   cluster | examples                                                                     |
|----------:|:-----------------------------------------------------------------------------|
|         1 | Södertälje, Luleå, Jönköping, Helsingborg, Uppsala, Linköping                |
|         2 | Jämtlandsbygden, Sjuhärad, Dalsland med omnejd, Vätterbygden, Gotland, Falun |

Figures: `s1_4_cluster_profiles.png`, `s1_5_features_by_cluster.png`.

## Sensitivity: what if size is added?

Adding log(mean MW) as a feature and re-running Ward at k = 2 gives ARI 0.11 against the size-free solution. Mean MW by cluster in that run: 1: 15.5, 2: 10.3.

## Excluded grid areas

|     |   coverage |   mean_mw |   max_14d_shift | reason                      |
|:----|-----------:|----------:|----------------:|:----------------------------|
| NHA |      0.751 |     52.84 |            1.46 | coverage < 95%              |
| KVM |      0.247 |      6.55 |            1.44 | coverage < 95%              |
| LDG |      0.247 |     22.57 |            1.27 | coverage < 95%              |
| MOR |      0.751 |     13.75 |            1.51 | coverage < 95%              |
| NBL |      0.499 |     41.76 |            1.54 | coverage < 95%              |
| VLB |      0.414 |      1.89 |            1.62 | coverage < 95%              |
| NHN |      0.414 |     15.18 |            1.51 | coverage < 95%              |
| OCK |      0.556 |      6.67 |            1.48 | coverage < 95%              |
| ORT |      0.414 |     24.55 |            1.49 | coverage < 95%              |
| PTE |      0.414 |     13.41 |            1.38 | coverage < 95%              |
| SBG |      0.833 |      2.32 |            5.39 | coverage < 95%              |
| SFP |      0.17  |     10.37 |            1.33 | coverage < 95%              |
| SHT |      0.332 |      5.04 |            1.51 | coverage < 95%              |
| SJB |      0.332 |     11.88 |            1.51 | coverage < 95%              |
| STH |      0.833 |    176.36 |            1.28 | coverage < 95%              |
| TBY |      0.499 |     26.87 |            1.5  | coverage < 95%              |
| TDN |      0.918 |      3.89 |            1.66 | coverage < 95%              |
| TRE |      0.247 |      2.39 |            1.57 | coverage < 95%              |
| VAB |      0.247 |      4.66 |            1.47 | coverage < 95%              |
| VAL |      0.499 |     94.62 |            1.46 | coverage < 95%              |
| VAT |      0.247 |     19.53 |            1.38 | coverage < 95%              |
| VGD |      0.17  |      6.37 |            1.4  | coverage < 95%              |
| KSA |      0.085 |      2.26 |            1.63 | coverage < 95%              |
| KOB |      0.414 |      4.59 |            1.59 | coverage < 95%              |
| VNB |      0.751 |      6.24 |            1.59 | coverage < 95%              |
| EKO |      0.751 |     12.46 |            1.76 | coverage < 95%              |
| GBN |      0.414 |     30.7  |            1.56 | coverage < 95%              |
| HAL |      0.414 |     65.04 |            1.57 | coverage < 95%              |
| DAP |      0.499 |      3.07 |            1.51 | coverage < 95%              |
| HBO |      0.332 |      7.05 |            1.48 | coverage < 95%              |
| HMM |      0.414 |      6.98 |            1.4  | coverage < 95%              |
| HVI |      0.332 |      2.31 |            1.55 | coverage < 95%              |
| EBN |      0.414 |      3.79 |            1.47 | coverage < 95%              |
| BEF |      0.833 |      1.61 |            1.43 | coverage < 95%              |
| AVD |      0.751 |      9.62 |            1.56 | coverage < 95%              |
| ASL |      0.414 |      2.33 |            1.46 | coverage < 95%              |
| ARS |      0.332 |      2.29 |            1.7  | coverage < 95%              |
| KKB |      0.414 |     10.37 |            1.56 | coverage < 95%              |
| BLE |      1     |      4.77 |            5.6  | level shift > 2x in 14 days |
| SKL |      1     |     12.44 |            7.24 | level shift > 2x in 14 days |
| DAN |      1     |      1.95 |            5.49 | level shift > 2x in 14 days |
| SUV |      1     |     17.85 |            2.2  | level shift > 2x in 14 days |
| VDN |      1     |      0.84 |           22.65 | level shift > 2x in 14 days |
| SMS |      1     |     38.25 |            6.87 | level shift > 2x in 14 days |
| SMN |      1     |     13.65 |            8.06 | level shift > 2x in 14 days |
| SKV |      1     |      3.11 |           14.49 | level shift > 2x in 14 days |
| SKT |      1     |     26.65 |           27.18 | level shift > 2x in 14 days |
| UPS |      1     |     21.39 |            8.69 | level shift > 2x in 14 days |
| BYG |      1     |      2.02 |           17.68 | level shift > 2x in 14 days |
| KRF |      1     |      0.56 |           10.37 | level shift > 2x in 14 days |
| KLK |      1     |      1.14 |            5.36 | level shift > 2x in 14 days |
| LKA |      1     |      8.72 |            3.16 | level shift > 2x in 14 days |
| LYX |      1     |      3.75 |           18.72 | level shift > 2x in 14 days |
| MEL |      1     |      6.39 |            5.64 | level shift > 2x in 14 days |
| MMO |      1     |     15.24 |            5.07 | level shift > 2x in 14 days |
| EKG |      1     |      0.72 |            6.43 | level shift > 2x in 14 days |
| HLD |      1     |      5.3  |            6.94 | level shift > 2x in 14 days |
| NRL |      1     |     17.29 |            9.96 | level shift > 2x in 14 days |
| AKB |      1     |      4.97 |            4.55 | level shift > 2x in 14 days |
| HAM |      1     |      1.66 |            4.4  | level shift > 2x in 14 days |
| OGO |      1     |     20.7  |            8.19 | level shift > 2x in 14 days |
| OLD |      1     |      1.66 |            8.4  | level shift > 2x in 14 days |
| SBR |      1     |      1.2  |            2.83 | level shift > 2x in 14 days |
| SRF |      1     |      0.18 |            1.47 | mean < 0.5 MW               |
| TYS |      1     |      0.34 |            1.89 | mean < 0.5 MW               |
| GAM |      1     |      0.05 |            1.6  | mean < 0.5 MW               |
| SBV |      1     |      0.25 |            1.59 | mean < 0.5 MW               |
| VBK |      1     |      0.49 |            1.68 | mean < 0.5 MW               |
| KBA |      1     |      0.35 |           16.59 | mean < 0.5 MW               |
| KHN |      1     |      0.33 |            1.36 | mean < 0.5 MW               |
| VGF |      1     |      0.24 |            1.54 | mean < 0.5 MW               |
| NSF |      1     |      0.36 |            1.87 | mean < 0.5 MW               |
| MYN |      1     |      0.37 |            1.54 | mean < 0.5 MW               |

Grid areas without any load-profile data in the API (32) are listed in `data/raw/esett_mga_metadata_SE.csv` (has_data = 0).