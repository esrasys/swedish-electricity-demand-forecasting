"""Part E - Yearly electricity use in 17 Swedish cities (municipalities), 2009-2024.

Data (downloaded 10 Dec 2026, files in data/raw/cities/):
  * SCB/Energimyndigheten table TAB3654: final electricity use (MWh) per municipality and
    consumer category. Some cells are suppressed for confidentiality (empty).
  * SCB table TAB638: population per municipality.
  * SMHI parameter 22 (monthly mean temperature), one station per city ->
    yearly heating degree days, base 17 C (sum of max(0, 17 - T_month) x days).

Questions:
  1. How different are cities in electricity use per person and sector mix?
  2. How strongly does electricity use in single-family houses follow the weather?
  3. How much did houses cut use in the 2022 energy crisis, after adjusting for weather?
  4. Which cities behave alike (the thesis regrouping idea, applied to cities)?
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

ROOT = Path(__file__).resolve().parents[1]
RAW, REP = ROOT / "data/raw/cities", ROOT / "reports"
FIG = REP / "figures"

CITIES = {  # municipality code: (name, latitude)
    "0180": ("Stockholm", 59.33), "1480": ("Göteborg", 57.71), "1280": ("Malmö", 55.60),
    "0380": ("Uppsala", 59.86), "0580": ("Linköping", 58.41), "1880": ("Örebro", 59.27),
    "1980": ("Västerås", 59.61), "1283": ("Helsingborg", 56.05), "0581": ("Norrköping", 58.59),
    "0680": ("Jönköping", 57.78), "1281": ("Lund", 55.70), "2480": ("Umeå", 63.83),
    "2180": ("Gävle", 60.67), "2281": ("Sundsvall", 62.39), "2580": ("Luleå", 65.58),
    "2482": ("Skellefteå", 64.75), "2584": ("Kiruna", 67.86),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

el = pd.read_csv(RAW / "scb_city_electricity_2009_2024.csv", dtype={"region": str})
hd = pd.read_csv(RAW / "smhi_city_hdd_2009_2024.csv", dtype={"region": str})
hd.loc[hd.months < 12, "hdd17"] = np.nan          # incomplete station years
df = el.merge(hd, on=["region", "year"], how="left")
df["city"] = df.region.map(lambda r: CITIES[r][0])
df["lat"] = df.region.map(lambda r: CITIES[r][1])
df["house_pc"] = df.c98 / df["pop"] * 1000        # kWh per resident, single-family houses
df["total_pc"] = df.c999 / df["pop"]              # MWh per resident, all users

# ---------- 1. profiles ----------
recent = df[df.year >= 2020].copy()
for col, name in [("c97", "flats"), ("c98", "houses"), ("c921", "industry"),
                  ("c951", "services"), ("c931", "public")]:
    recent[f"sh_{name}"] = recent[col] / recent.c999
prof = recent.groupby("city").agg(
    pop=("pop", "last"), total_pc=("total_pc", "median"), house_pc=("house_pc", "median"),
    sh_industry=("sh_industry", "median"), sh_services=("sh_services", "median"),
    sh_flats=("sh_flats", "median"), sh_houses=("sh_houses", "median"),
    sh_public=("sh_public", "median"), mean_hdd=("hdd17", "mean"), lat=("lat", "first"))

# ---------- 2-3. weather sensitivity and crisis gap (houses only) ----------
MIN_YEARS = 10
rows, curves = [], {}
for city, g in df.groupby("city"):
    g = g.dropna(subset=["house_pc", "hdd17"]).sort_values("year")
    pre = g[g.year <= 2021]
    X = sm.add_constant(np.column_stack([pre.hdd17 / 1000, pre.year - 2015]))
    fit = sm.RLM(np.log(pre.house_pc), X, M=sm.robust.norms.HuberT()).fit()
    post = g[g.year >= 2022]
    Xp = sm.add_constant(np.column_stack([post.hdd17 / 1000, post.year - 2015]), has_constant="add")
    gap = (post.house_pc.values / np.exp(Xp @ fit.params.values) - 1) * 100
    gaps = dict(zip(post.year, gap))
    if len(pre) < MIN_YEARS:   # too many confidential years for a stable fit
        rows.append({"city": city, "n_pre_years": len(pre)}); continue
    rows.append({"city": city, "n_pre_years": len(pre),
                 "pct_per_100_hdd": (np.exp(fit.params.iloc[1] / 10) - 1) * 100,
                 "se_pct_per_100_hdd": fit.bse.iloc[1] / 10 * 100,
                 "trend_pct_per_year": (np.exp(fit.params.iloc[2]) - 1) * 100,
                 "gap_2022": gaps.get(2022), "gap_2023": gaps.get(2023), "gap_2024": gaps.get(2024)})
sens = pd.DataFrame(rows).set_index("city")
prof = prof.join(sens)

# ---------- 4. grouping ----------
feat = pd.DataFrame({
    "log_total_pc": np.log(prof.total_pc), "industry": prof.sh_industry,
    "house_pc": prof.house_pc, "services": prof.sh_services, "climate": prof.mean_hdd})
feat = feat.fillna(feat.median())
Z = linkage(((feat - feat.mean()) / feat.std()).values, "ward")
prof["group"] = fcluster(Z, 4, "maxclust")

prof = prof.sort_values("lat", ascending=False)
out = prof.round({"total_pc": 2, "house_pc": 0, "mean_hdd": 0, "pct_per_100_hdd": 2, "se_pct_per_100_hdd": 2,
                  "trend_pct_per_year": 2, "gap_2022": 1, "gap_2023": 1, "gap_2024": 1,
                  **{c: 3 for c in prof.columns if c.startswith("sh_")}})
out.to_csv(REP / "e_city_profiles.csv")

# data-quality notes: suppressed cells and big jumps
supp = el.drop(columns=["region", "year", "pop"]).isna().groupby(el.region).sum().sum(axis=1)
jumps = []
for city, g in df.sort_values("year").groupby("city"):
    for col in ["c999", "c97", "c98", "c921", "c951"]:
        s = g.set_index("year")[col].dropna()
        ch = s.pct_change().abs()
        for y, v in ch[ch > 0.35].items():
            jumps.append(f"{city} {col} {y}: {v:+.0%}")

# ---------- figures ----------
FIG.mkdir(exist_ok=True)
# e1: use per resident and sector mix
p = prof.sort_values("total_pc")
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 5.2), sharey=True, gridspec_kw={"width_ratios": [1, 1.4]})
a.barh(p.index, p.total_pc, color=BLUE, height=0.6)
for y, v in enumerate(p.total_pc):
    a.text(v + 0.5, y, f"{v:.1f}", va="center", color=INK, fontsize=8)
a.set_xlabel("MWh per resident per year (median 2020–2024)")
a.grid(axis="x", color=GRID); a.set_axisbelow(True)
left = np.zeros(len(p))
for col, lab, c in [("sh_houses", "Houses", ORANGE), ("sh_flats", "Flats", YELLOW),
                    ("sh_services", "Services", AQUA), ("sh_industry", "Industry", BLUE)]:
    v = p[col].fillna(0).values * 100
    b.barh(p.index, v, left=left, color=c, height=0.6, label=lab, edgecolor="white", linewidth=1)
    left += v
b.set_xlim(0, 100); b.set_xlabel("Share of electricity use, % (rest: public, transport, other)")
b.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8)
fig.suptitle("Electricity use per resident and by sector, 17 Swedish municipalities", x=0.01, ha="left", color=INK)
fig.text(0.01, 0.005, "Source: SCB/Energimyndigheten TAB3654, TAB638. Some sector cells are confidential; "
         "missing shares are left blank.", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.97)); fig.savefig(FIG / "e1_city_use_and_mix.png", dpi=160); plt.close()

# e2: climate vs heating sensitivity
q = prof.dropna(subset=["pct_per_100_hdd"])
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.errorbar(q.mean_hdd, q.pct_per_100_hdd, yerr=1.96 * q.se_pct_per_100_hdd, fmt="none", ecolor=GRID, elinewidth=2)
ax.scatter(q.mean_hdd, q.pct_per_100_hdd, s=q["pop"] / 2500 + 15, color=BLUE,
           alpha=0.85, edgecolor="white", linewidth=1.5)
OFF = {"Malmö": (-38, 6), "Lund": (-30, -12), "Göteborg": (6, 6), "Helsingborg": (6, -10),
       "Norrköping": (-64, -3), "Örebro": (-12, 9), "Västerås": (-54, -3), "Linköping": (6, -10),
       "Jönköping": (6, 4)}
for c, r in q.iterrows():
    ax.annotate(c, (r.mean_hdd, r.pct_per_100_hdd), xytext=OFF.get(c, (6, 3)), textcoords="offset points",
                fontsize=8, color=INK)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Heating degree days per year, base 17 °C (mean 2009–2024)")
ax.set_ylabel("% more house electricity per +100 degree days")
ax.grid(color=GRID); ax.set_axisbelow(True)
ax.set_title("How much single-family house electricity rises in a colder year", loc="left", color=INK)
fig.text(0.01, 0.005, "Robust regression per city on 2009–2021: log(kWh per resident) ~ degree days + trend.\n"
         "Dot size = population; grey bars = 95% interval. Kiruna, Luleå, Umeå left out (<10 usable years).", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "e2_heating_sensitivity.png", dpi=160); plt.close()

# e3: crisis gap
g = prof.dropna(subset=["pct_per_100_hdd"]).assign(g2324=lambda d: d[["gap_2023", "gap_2024"]].mean(axis=1)).sort_values("g2324")
fig, ax = plt.subplots(figsize=(7, 4.6))
y = np.arange(len(g))
ax.barh(y + 0.2, g.gap_2022, height=0.38, color=ORANGE, label="2022")
ax.barh(y - 0.2, g.g2324, height=0.38, color=BLUE, label="2023–2024 average")
ax.set_yticks(y, g.index); ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("House electricity vs weather-adjusted pre-crisis trend, %")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Electricity use in single-family houses after the 2022 price shock", loc="left", color=INK)
fig.text(0.01, 0.005, "Expected use = model fitted on 2009–2021 with that year's degree days.",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / "e3_crisis_gap.png", dpi=160); plt.close()

# e4: dendrogram
fig, ax = plt.subplots(figsize=(7, 4.8))
dendrogram(Z, labels=feat.index.tolist(), ax=ax, color_threshold=0, above_threshold_color=INK2,
           leaf_font_size=8, orientation="left")
ax.set_title("Cities grouped by use per resident, industry and services share, house use and climate",
             loc="left", color=INK, fontsize=9)
ax.set_xlabel("Ward distance"); ax.spines["left"].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "e4_city_dendrogram.png", dpi=160); plt.close()

with open(REP / "e_summary.txt", "w") as f:
    f.write(out.to_string() + "\n\nSuppressed cells per municipality code:\n" + supp.to_string()
            + "\n\nYear-on-year jumps over 35% (likely reclassification or one-off events):\n"
            + "\n".join(jumps) + "\n")
print(out[["pop", "total_pc", "house_pc", "sh_industry", "sh_services", "sh_houses", "sh_flats",
           "mean_hdd", "pct_per_100_hdd", "se_pct_per_100_hdd", "trend_pct_per_year", "gap_2022", "gap_2023", "gap_2024",
           "group", "n_pre_years"]].to_string())
print("\nJumps:\n" + "\n".join(jumps))
