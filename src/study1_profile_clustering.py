"""
Study 1 - Regional demand profiling and clustering (metering grid areas, Dec 2025 - Nov 2026).

What is clustered: Swedish *distribution metering grid areas* (MGAs). For each MGA we use eSett's hourly
"load profile" (EXP18): the consumption of customers settled by profile in that grid area (mostly households
and small businesses), in MWh per hour = mean MW. It is NOT the grid area's total consumption.

Method (PhD workflow): profile features -> log/standardise -> correlations + VIF -> Ward hierarchical
clustering -> K-means for k = 2..8 -> compare assignments (ARI) -> silhouette, Dunn, Calinski-Harabasz
-> interpret clusters on the original (unstandardised) features.

Usage: python3 src/study1_profile_clustering.py [K]      (K = number of clusters to interpret; default 2)
"""
import sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG, REP = ROOT / "data/raw", ROOT / "data/processed", ROOT / "reports/figures", ROOT / "reports"
K_FINAL = int(sys.argv[1]) if len(sys.argv) > 1 else 2
KS = range(2, 9)
RNG = np.random.default_rng(42)
HDD_BASE = 17.0
MIN_COVERAGE, MIN_MEAN_MW, MAX_SHIFT = 0.95, 0.5, 2.0

# ---------------- calendar ----------------
def easter(y):
    a, b, c = y % 19, y // 100, y % 100; d, e = b // 4, b % 4
    f = (b + 8) // 25; g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    return date(y, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)

def holidays_se(years):
    s = set()
    for y in years:
        e = easter(y); mid = next(date(y, 6, d) for d in range(19, 26) if date(y, 6, d).weekday() == 4)
        sai = next(date(y, 10, 31) + timedelta(d) for d in range(7) if (date(y, 10, 31) + timedelta(d)).weekday() == 5)
        s |= {date(y,1,1), date(y,1,6), e-timedelta(2), e, e+timedelta(1), date(y,5,1), e+timedelta(39), e+timedelta(49),
              date(y,6,6), mid, mid+timedelta(1), sai, date(y,12,24), date(y,12,25), date(y,12,26), date(y,12,31)}
    return s

# ---------------- load ----------------
w = pd.read_csv(RAW / "esett_loadprofile_hourly_mga_2025-12_2026-11.csv")
w.index = pd.to_datetime(w.pop("timestamp_utc"), utc=True)
meta = pd.read_csv(RAW / "esett_mga_metadata_SE.csv").set_index("mga_code")
grid = pd.date_range(w.index.min(), w.index.max(), freq="h")
w = -w.reindex(grid)                                  # MW, consumption positive
n_hours = len(grid)

cov = w.notna().mean(); mean_mw = w.mean()
# Structural breaks: largest ratio between the mean of two adjacent 14-day windows (either direction).
# Weather alone never moves profile demand by more than ~1.85x in two weeks; larger jumps mean customers were
# moved out of (or into) profile settlement or the grid area was reorganised.
dly = w.resample("D").mean()
before = dly.rolling(14).mean(); after = dly[::-1].rolling(14).mean()[::-1].shift(-1)
ratio = (after / before).replace(0, np.nan)
shift = np.fmax(ratio.max(), (1 / ratio).max()).fillna(np.inf)
keep = (cov >= MIN_COVERAGE) & (mean_mw >= MIN_MEAN_MW) & ((w < 0).sum() == 0) & (shift <= MAX_SHIFT)
excluded = pd.DataFrame({"coverage": cov.round(3), "mean_mw": mean_mw.round(2), "max_14d_shift": shift.round(2)})[~keep]
excluded["reason"] = np.where(excluded.coverage < MIN_COVERAGE, "coverage < 95%",
                     np.where(excluded.mean_mw < MIN_MEAN_MW, "mean < 0.5 MW",
                     np.where(excluded.max_14d_shift > MAX_SHIFT, "level shift > 2x in 14 days", "negative values")))
w = w.loc[:, keep].interpolate(limit=3, limit_area="inside")
print(f"MGAs with data: {len(keep)}, kept: {keep.sum()}, excluded: {len(excluded)}")

lt = w.index.tz_convert("Europe/Stockholm")
ldate = pd.Index(lt.date); hour = lt.hour; month = lt.month; dow = lt.dayofweek
hol = pd.Index(ldate).isin(holidays_se([2025, 2026]))

# temperature: the bidding area's SMHI station (one per area)
tp = pd.read_csv(RAW / "smhi_temperature_hourly_SE1-SE4.csv", parse_dates=["timestamp_utc"])
tp = tp.pivot(index="timestamp_utc", columns="bidding_area", values="temperature_c").reindex(grid).interpolate(limit=6)
tday = tp.groupby(ldate).mean()

# ---------------- features ----------------
day = w.groupby(ldate).mean()                         # daily mean MW (local days)
dmeta = pd.DataFrame(index=day.index)
dd = pd.to_datetime(day.index)
dmeta["dow"] = dd.dayofweek; dmeta["hol"] = day.index.isin(holidays_se([2025, 2026]))

def slope(y, hdd, dm):
    X = np.column_stack([np.ones(len(y)), hdd, pd.get_dummies(dm.dow, drop_first=True).values.astype(float), dm.hol.astype(float)])
    ok = ~np.isnan(y) & ~np.isnan(hdd)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return b[1]

rows = {}
winter, summer = np.isin(month, [12, 1, 2]), np.isin(month, [6, 7, 8])
wkday, wkend = (dow < 5) & ~hol, dow >= 5
for c in w.columns:
    s = w[c].values; m = np.nanmean(s)
    prof = pd.Series(s).groupby(hour).mean().values / m          # normalised mean 24-h profile
    zone = meta.loc[c, "bidding_area"]
    td = tday[zone].reindex(day.index).values
    yd = day[c].values
    b = slope(yd, np.clip(HDD_BASE - td, 0, None), dmeta)
    rows[c] = {
        "mean_mw": m, "sd_mw": np.nanstd(s), "max_mw": np.nanmax(s),
        "cv": np.nanstd(s) / m,
        "winter_summer_ratio": np.nanmean(s[winter]) / np.nanmean(s[summer]),
        "peak_to_average": np.nanquantile(s, 0.99) / m,
        "weekday_weekend_ratio": np.nanmean(s[wkday]) / np.nanmean(s[wkend]),
        "intraday_amplitude": prof.max() - prof.min(),
        "night_ratio": prof[1:6].mean(), "morning_ratio": prof[7:10].mean(), "evening_ratio": prof[17:21].mean(),
        "peak_hour": int(prof.argmax()),
        "temp_corr": pd.Series(yd).corr(pd.Series(td)),
        "temp_slope_mw": b, "temp_slope_pct": 100 * b / m,
    }
F = pd.DataFrame(rows).T.astype(float)
F.insert(0, "bidding_area", meta.loc[F.index, "bidding_area"]); F.insert(1, "mga_name", meta.loc[F.index, "mga_name"])
F.to_csv(OUT / "study1_mga_features.csv", float_format="%.4f")
PROFILES = pd.DataFrame({c: w[c].groupby(hour).mean() / w[c].mean() for c in w.columns}).T
MONTHLY = pd.DataFrame({c: w[c].groupby(month).mean() / w[c].mean() for c in w.columns}).T

# ---------------- feature set, transform, standardise ----------------
CAND = ["cv", "winter_summer_ratio", "peak_to_average", "weekday_weekend_ratio", "intraday_amplitude",
        "night_ratio", "morning_ratio", "evening_ratio", "temp_corr", "temp_slope_pct"]
LOGF = ["winter_summer_ratio", "peak_to_average", "weekday_weekend_ratio", "cv"]
T = F[CAND].copy()
for c in LOGF: T[c] = np.log(T[c])
corr_all = T.corr()

def vif(df):
    R = np.corrcoef(df.values, rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(R)), index=df.columns)

vif_log, cur = [], list(CAND)
while True:
    v = vif(T[cur])
    vif_log.append(v.round(1).to_dict())
    if v.max() <= 5: break
    drop = v.idxmax(); print(f"VIF: drop {drop} ({v.max():.1f})"); cur.remove(drop)
FEATS = cur
Z = (T[FEATS] - T[FEATS].mean()) / T[FEATS].std(ddof=0)
outl = (Z.abs() > 4).any(axis=1)
X = Z.values

# ---------------- clustering ----------------
D = squareform(pdist(X))

def silhouette(lab):
    s = np.zeros(len(lab))
    for i in range(len(lab)):
        same = lab == lab[i]; same[i] = False
        if same.sum() == 0: continue
        a = D[i, same].mean(); b = min(D[i, lab == k].mean() for k in np.unique(lab) if k != lab[i])
        s[i] = (b - a) / max(a, b)
    return s.mean()

def ch(lab):
    n, ks = len(lab), np.unique(lab); g = X.mean(0)
    B = sum((lab == k).sum() * ((X[lab == k].mean(0) - g) ** 2).sum() for k in ks)
    W = sum(((X[lab == k] - X[lab == k].mean(0)) ** 2).sum() for k in ks)
    return (B / (len(ks) - 1)) / (W / (n - len(ks)))

def dunn(lab):
    ks = np.unique(lab)
    inter = min(D[np.ix_(lab == a, lab == b)].min() for i, a in enumerate(ks) for b in ks[i + 1:])
    intra = max(D[np.ix_(lab == k, lab == k)].max() for k in ks)
    return inter / intra

def ari(a, b):
    ct = pd.crosstab(a, b).values; comb = lambda x: x * (x - 1) / 2
    sij, sa, sb, n = comb(ct).sum(), comb(ct.sum(1)).sum(), comb(ct.sum(0)).sum(), comb(ct.sum())
    exp = sa * sb / n
    return (sij - exp) / ((sa + sb) / 2 - exp)

def kmeans(k, n_init=100):
    best, bl = np.inf, None
    for _ in range(n_init):
        c, l = kmeans2(X, k, minit="++", seed=RNG, iter=300)
        if len(np.unique(l)) < k: continue
        inert = ((X - c[l]) ** 2).sum()
        if inert < best: best, bl = inert, l
    return bl + 1, best

L = linkage(X, method="ward")
res, labels = [], {}
for k in KS:
    lw = fcluster(L, k, "maxclust"); lk, inert = kmeans(k)
    labels[("ward", k)], labels[("kmeans", k)] = lw, lk
    res.append({"k": k, "silhouette_ward": silhouette(lw), "silhouette_kmeans": silhouette(lk),
                "CH_ward": ch(lw), "CH_kmeans": ch(lk), "dunn_ward": dunn(lw), "dunn_kmeans": dunn(lk),
                "ARI_ward_vs_kmeans": ari(lw, lk), "smallest_cluster_ward": np.bincount(lw)[1:].min(),
                "smallest_cluster_kmeans": np.bincount(lk)[1:].min(), "kmeans_inertia": inert})
IDX = pd.DataFrame(res).set_index("k")
print(IDX.round(3).to_string())

# sensitivity: add absolute size (log mean MW) to the feature set
Zs = np.column_stack([X, ((np.log(F.mean_mw) - np.log(F.mean_mw).mean()) / np.log(F.mean_mw).std(ddof=0)).values])
ls = fcluster(linkage(Zs, "ward"), K_FINAL, "maxclust")
ari_size = ari(labels[("ward", K_FINAL)], ls)
size_corr = pd.Series(ls).groupby(ls).apply(lambda i: F.mean_mw.values[i.index].mean())

# ---------------- interpret final k ----------------
lab = labels[("kmeans", K_FINAL)]
# order clusters by winter/summer ratio so names are stable
order = F.groupby(lab).winter_summer_ratio.median().sort_values().index
remap = {old: new for new, old in enumerate(order, 1)}
lab = np.array([remap[x] for x in lab])
lw_final = labels[("ward", K_FINAL)]
F["cluster"] = lab; F["cluster_ward"] = lw_final; F["outlier_z4"] = outl.astype(int).values
F.to_csv(OUT / "study1_mga_features.csv", float_format="%.4f")
SHOW = ["mean_mw", "cv", "winter_summer_ratio", "peak_to_average", "weekday_weekend_ratio", "intraday_amplitude",
        "night_ratio", "morning_ratio", "evening_ratio", "peak_hour", "temp_corr", "temp_slope_mw", "temp_slope_pct"]
summary = F.groupby("cluster")[SHOW].median().round(3)
summary.insert(0, "n", F.groupby("cluster").size())
zone_mix = pd.crosstab(F.cluster, F.bidding_area)
examples = F.sort_values("mean_mw", ascending=False).groupby("cluster").mga_name.apply(lambda s: ", ".join(s.head(6)))
xtab = pd.crosstab(pd.Series(lab, name="K-means"), pd.Series(lw_final, name="Ward"))

# ---------------- figures ----------------
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = ["#2a6f97", "#e07a5f", "#3d8b5f", "#8e6bbf", "#c9a227", "#5c6b73", "#b5485d", "#4ea8de"]

fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(corr_all, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(CAND)), CAND, rotation=60, ha="right"); ax.set_yticks(range(len(CAND)), CAND)
for i in range(len(CAND)):
    for j in range(len(CAND)): ax.text(j, i, f"{corr_all.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, shrink=.8); ax.set_title("S1.1 Correlation of candidate profile features (logged ratios)")
fig.tight_layout(); fig.savefig(FIG / "s1_1_feature_correlation.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
dendrogram(L, no_labels=True, color_threshold=L[-(K_FINAL - 1), 2], ax=ax)
ax.set_title(f"S1.2 Ward dendrogram of {len(F)} grid areas (cut at k = {K_FINAL})"); ax.set_ylabel("Ward distance")
fig.tight_layout(); fig.savefig(FIG / "s1_2_ward_dendrogram.png"); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(12, 3))
for ax, (m, t) in zip(axs, [("silhouette", "Silhouette (higher better)"), ("CH", "Calinski–Harabasz"), ("dunn", "Dunn"), ("ARI", "ARI Ward vs K-means")]):
    if m == "ARI": ax.plot(IDX.index, IDX.ARI_ward_vs_kmeans, "o-", color=COL[5])
    else:
        ax.plot(IDX.index, IDX[f"{m}_ward"], "o-", color=COL[0], label="Ward")
        ax.plot(IDX.index, IDX[f"{m}_kmeans"], "s--", color=COL[1], label="K-means")
    ax.axvline(K_FINAL, color="grey", lw=.8, ls=":"); ax.set_title(t); ax.set_xlabel("k")
axs[0].legend(frameon=False); fig.suptitle("S1.3 Cluster validity by number of clusters"); fig.tight_layout()
fig.savefig(FIG / "s1_3_validity_indices.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for k in sorted(np.unique(lab)):
    p = PROFILES[lab == k]; mm = MONTHLY[lab == k]
    axs[0].plot(range(24), p.median(), color=COL[k - 1], lw=2, label=f"Cluster {k} (n={(lab == k).sum()})")
    axs[0].fill_between(range(24), p.quantile(.25), p.quantile(.75), color=COL[k - 1], alpha=.15)
    axs[1].plot(range(1, 13), mm.median(), color=COL[k - 1], lw=2)
    axs[1].fill_between(range(1, 13), mm.quantile(.25), mm.quantile(.75), color=COL[k - 1], alpha=.15)
axs[0].set_title("Daily profile (hour mean ÷ annual mean), median and IQR"); axs[0].set_xlabel("Local hour")
axs[1].set_title("Seasonal profile (month mean ÷ annual mean)"); axs[1].set_xlabel("Month"); axs[1].set_xticks(range(1, 13))
axs[0].axhline(1, color="grey", lw=.6); axs[1].axhline(1, color="grey", lw=.6); axs[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"S1.4 Cluster profiles (K-means, k = {K_FINAL})"); fig.tight_layout(); fig.savefig(FIG / "s1_4_cluster_profiles.png"); plt.close(fig)

BOX = ["winter_summer_ratio", "temp_slope_pct", "weekday_weekend_ratio", "intraday_amplitude", "evening_ratio", "mean_mw"]
fig, axs = plt.subplots(1, len(BOX), figsize=(14, 3.2))
for ax, f in zip(axs, BOX):
    ax.boxplot([F.loc[F.cluster == k, f] for k in sorted(F.cluster.unique())], widths=.6, showfliers=True,
               flierprops={"markersize": 2})
    ax.set_title(f, fontsize=8); ax.set_xlabel("cluster")
    if f == "mean_mw": ax.set_yscale("log")
fig.suptitle("S1.5 Original (unstandardised) features by cluster"); fig.tight_layout(); fig.savefig(FIG / "s1_5_features_by_cluster.png"); plt.close(fig)

# ---------------- report ----------------
md = lambda df, **kw: df.to_markdown(**kw)
R = [f"# Study 1 results: clustering Swedish grid areas by demand profile (k = {K_FINAL})", "",
     "## What was clustered",
     f"- **Unit:** distribution metering grid areas (MGAs). {len(keep)} of 276 Swedish distribution MGAs have load-profile data; "
     f"{len(F)} kept, {len(excluded)} excluded (coverage < 95% of hours, mean < 0.5 MW, negative values, or a level shift: mean demand more than doubling or halving between two adjacent 14-day windows, which weather alone never causes).",
     "- **Series:** eSett EXP18 hourly *load profile* = consumption of profile-settled customers in the grid area "
     "(mostly households and small businesses), MW. Not total grid-area demand, so large industry is excluded by construction.",
     "- **Period:** 1 Dec 2025 – 30 Nov 2026 (one full year, all in the 15-minute settlement era, summed to hours).",
     "- **Temperature:** the bidding area's SMHI station (Luleå, Sundsvall, Stockholm, Malmö). Within-area climate differences are not captured.", "",
     "## Features (per grid area)",
     "| Feature | Definition |", "|---|---|",
     "| mean_mw, sd_mw | Mean and SD of hourly demand (absolute; used for interpretation only) |",
     "| cv | SD ÷ mean (normalised variability) |",
     "| winter_summer_ratio | Mean Dec–Feb ÷ mean Jun–Aug |",
     "| peak_to_average | 99th percentile hour ÷ mean |",
     "| weekday_weekend_ratio | Mean non-holiday weekday ÷ mean Sat–Sun |",
     "| intraday_amplitude | Max − min of the normalised mean 24-h profile |",
     "| night/morning/evening_ratio | Normalised profile at 01–05, 07–09, 17–20 local time |",
     "| temp_corr | Correlation of daily mean demand with daily mean temperature |",
     "| temp_slope_mw / _pct | OLS slope of daily demand on heating degree days (17 °C), controlling for weekday and holidays; MW and % of mean per °C |", "",
     "Ratios and cv are log-transformed, then all clustering features are standardised (z-scores). Absolute size is **not** a clustering feature.", "",
     "## Correlations and multicollinearity", "", "Figure: `reports/figures/s1_1_feature_correlation.png`.", "",
     "VIF at each step (features with VIF > 5 removed one at a time):", ""]
for i, v in enumerate(vif_log): R.append(f"- Step {i + 1}: " + ", ".join(f"{k} {x}" for k, x in v.items()))
R += ["", f"**Clustering features ({len(FEATS)}):** " + ", ".join(FEATS), "",
      f"Grid areas with any |z| > 4 (kept, flagged): {int(outl.sum())} — " + ", ".join(F.index[outl.values].map(lambda c: f"{F.loc[c, 'mga_name']}")), "",
      "## Ward and K-means, k = 2…8", "", "Figures: `s1_2_ward_dendrogram.png`, `s1_3_validity_indices.png`.", "",
      md(IDX.round(3)), "",
      f"## Final solution: k = {K_FINAL} (K-means, clusters numbered by winter/summer ratio)", "",
      "Agreement with Ward at the same k (rows K-means, columns Ward):", "", md(xtab), "",
      f"Adjusted Rand index Ward vs K-means: {IDX.loc[K_FINAL, 'ARI_ward_vs_kmeans']:.2f}.", "",
      "### Cluster medians on the original scale", "", md(summary), "",
      "### Bidding-area mix", "", md(zone_mix), "",
      "### Largest grid areas in each cluster", "", md(examples.to_frame("examples")), "",
      "Figures: `s1_4_cluster_profiles.png`, `s1_5_features_by_cluster.png`.", "",
      "## Sensitivity: what if size is added?", "",
      f"Adding log(mean MW) as a feature and re-running Ward at k = {K_FINAL} gives ARI {ari_size:.2f} against the size-free solution. "
      "Mean MW by cluster in that run: " + ", ".join(f"{k}: {v:.1f}" for k, v in size_corr.items()) + ".", "",
      "## Excluded grid areas", "", md(excluded.sort_values("reason")) if len(excluded) else "None.", "",
      "Grid areas without any load-profile data in the API (32) are listed in `data/raw/esett_mga_metadata_SE.csv` (has_data = 0)."]
(REP / f"study1_clustering_k{K_FINAL}.md").write_text("\n".join(R))
print("\n".join(R[-60:]))
