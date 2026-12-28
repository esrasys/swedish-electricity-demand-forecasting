import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, set_link_color_palette
F = pd.read_csv("data/processed/study1_mga_features.csv", index_col=0)
FEATS = ["peak_to_average","weekday_weekend_ratio","night_ratio","morning_ratio","temp_corr","temp_slope_pct"]
T = F[FEATS].copy()
for c in ["peak_to_average","weekday_weekend_ratio"]: T[c] = np.log(T[c])
Z = ((T - T.mean()) / T.std(ddof=0)).values
L = linkage(Z, "ward")
assert (fcluster(L, 2, "maxclust") == F.cluster_ward.values).all()
COL = {1: "#2a6f97", 2: "#e07a5f"}
labels = [f"{n} ({z})" for n, z in zip(F.mga_name, F.bidding_area)]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(8.5, 24))
d = dendrogram(L, orientation="left", labels=labels, color_threshold=0, above_threshold_color="#8a9299",
               leaf_font_size=6.2, ax=ax)
for t in ax.get_yticklabels():
    i = labels.index(t.get_text()); t.set_color(COL[int(F.cluster.iloc[i])])
cut = (L[-1, 2] + L[-2, 2]) / 2
ax.axvline(cut, color="#444", ls="--", lw=.8); ax.text(cut, 5, "  cut for 2 groups", fontsize=7, va="bottom", ha="left")
ax.set_xlabel("Ward distance (standardised features)")
ax.set_title("Ward dendrogram of 171 Swedish grid areas\nLabel colour = K-means group: blue town profile (67), orange heating-dominated (104)",
             loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("reports/figures/s1_2b_ward_dendrogram_labelled.png", dpi=150)
# agreement summary
print(pd.crosstab(F.cluster, F.cluster_ward))
