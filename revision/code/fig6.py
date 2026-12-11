"""Corrected Figure 6 (panel order now matches caption; Red counts annotated correctly).
Data: archived locked warning assignments and comparisons (unchanged analysis)."""
import paths
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REL = str(paths.ARCH / "mixed_pb_sn_warning") + "/"
a = pd.read_csv(REL + "mixed_pb_sn_warning_assignments.csv.gz")
comp = pd.read_csv(REL + "mixed_pb_sn_warning_comparisons.csv")
met = pd.read_csv(REL + "mixed_pb_sn_warning_metrics.csv")
T = ["PCE", "Voc", "Jsc", "FF"]
LAB = {"PCE": "PCE", "Voc": r"$V_{\mathrm{OC}}$", "Jsc": r"$J_{\mathrm{SC}}$", "FF": "FF"}
AMB, RED = "#E6AF2D", "#F14040"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 15, "axes.labelsize": 17,
                     "xtick.labelsize": 15, "ytick.labelsize": 16, "legend.fontsize": 15,
                     "axes.linewidth": 1.1, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic"})
fig, ax = plt.subplots(1, 3, figsize=(18.76, 5.36), gridspec_kw=dict(wspace=0.32))

# (a) tier assignments
cnt = a.groupby(["target", "warning_tier"]).size().unstack(fill_value=0).reindex(T)
assert cnt.sum(1).eq(98).all()
y = np.arange(4)
am, rd = cnt["Amber"].to_numpy(), cnt["Red"].to_numpy()
ax[0].barh(y, 100 * am / 98, color=AMB, height=0.75, label="Amber")
ax[0].barh(y, 100 * rd / 98, left=100 * am / 98, color=RED, height=0.75, label="Red")
for i in range(4):
    ax[0].text(50 * am[i] / 98, i, f"{am[i]}", ha="center", va="center", color="#333333", fontweight="bold", fontsize=15)
    ax[0].text(100 * am[i] / 98 + 50 * rd[i] / 98, i, f"{rd[i]}", ha="center", va="center", color="white", fontweight="bold", fontsize=15)
ax[0].set_yticks(y, [LAB[t] for t in T]); ax[0].invert_yaxis(); ax[0].set_xlim(0, 100)
ax[0].set_xlabel("Future mixed Pb-Sn device records (%)")
ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncol=1, handlelength=2.2, borderaxespad=0.1)

# (b) Red/Amber MAE ratios (archived DOI-cluster bootstrap CIs)
c = comp[comp.evaluation.eq("Publication-balanced")].set_index("target").reindex(T)
r, lo, hi = c.MAE_ratio_Red_over_Amber.to_numpy(), c.MAE_ratio_CI_low.to_numpy(), c.MAE_ratio_CI_high.to_numpy()
ax[1].errorbar(r, y, xerr=[r - lo, hi - r], fmt="o", color="#C00E0E", ecolor="#C00E0E", capsize=4, markersize=9, elinewidth=1.3)
ax[1].axvline(1.0, color="#555B63", ls="--", lw=1)
for i in range(4):
    ax[1].text(r[i] + 0.12, i - 0.12, f"{r[i]:.2f}×", color="#C00E0E", fontsize=15, va="bottom")
ax[1].set_yticks(y, [LAB[t] for t in T]); ax[1].invert_yaxis(); ax[1].set_ylim(3.5, -0.5)
ax[1].set_xlabel("Publication-balanced MAE ratio (Red / Amber)")
ax[1].set_xlim(0.5, 4.6); ax[1].set_xticks(np.arange(1, 4.51, 0.5)); ax[1].set_xticklabels([f"{v:.1f}" for v in np.arange(1, 4.51, 0.5)])

# (c) chronological PCE predictions
p = a[a.target.eq("PCE")]
for tier, col in [("Amber", "#E7A645"), ("Red", "#C74F43")]:
    b = p[p.warning_tier.eq(tier)]
    ax[2].scatter(b.y_true, b.y_pred, s=55, alpha=0.75, color=col, edgecolor="white", linewidth=0.6, label=tier)
ax[2].plot([0, 21.5], [0, 21.5], ls="--", color="#555B63", lw=1)
ax[2].set_xlim(-0.5, 21.5); ax[2].set_ylim(-0.5, 21.5)
ax[2].set_xticks(np.arange(0, 21, 2.5)); ax[2].set_yticks(np.arange(0, 21, 2.5))
ax[2].set_xlabel("Measured PCE (%)"); ax[2].set_ylabel("Predicted PCE (%)")
ax[2].grid(color="#9CA3AF", lw=0.6); ax[2].set_axisbelow(True)
ax[2].legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
m = met[met.target.eq("PCE") & met.evaluation.eq("Publication-balanced")].set_index("warning_tier")
ax[2].text(0.985, 0.03, f"Amber MAE {m.loc['Amber','MAE']:.2f}\nRed MAE {m.loc['Red','MAE']:.2f}\nAll bias {m.loc['All','bias']:.2f}",
           transform=ax[2].transAxes, ha="right", va="bottom", fontsize=14, linespacing=1.0, multialignment="left",
           bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#555555", lw=0.8))
for k, axx in enumerate(ax):
    axx.text(-0.2 if k < 2 else -0.24, 1.07, f"({'abc'[k]})", transform=axx.transAxes, fontsize=24, va="bottom")
fig.savefig(paths.FIG_S + "Figure_6.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(paths.FIG_S + "Figure_6.pdf", bbox_inches="tight", facecolor="white")
print(cnt, "\n", c[["MAE_ratio_Red_over_Amber", "MAE_ratio_CI_low", "MAE_ratio_CI_high"]])
