"""Corrected Figure 2 from the reproduced (bit-identical) baseline predictions.
Changes vs original: legend/axis typos fixed, bootstrap 95% CIs drawn in (c) as stated in
the caption, terminology unified (Row-wise), V_OC/J_SC subscripts."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import common as C

R = C.ROOT
p = pd.read_csv(R / "results/preds_baseline.csv.gz")
p = p[p.weighting.eq("Unweighted")]
split = pd.read_csv(C.DATA / "split_manifest.csv")
feat, num, tgt, meta, _, raw = C.load_all()
# dummy (training-partition mean) MAE per scheme/target
dummy = {}
for scheme, fold, off, tr, te in C.partitions(split, which=("row", "grouped", "chrono")):
    for t in C.TARGETS:
        dummy.setdefault((scheme, t), []).append(np.abs(tgt[t].iloc[te] - tgt[t].iloc[tr].mean()).to_numpy())
dummy = {k: np.concatenate(v).mean() for k, v in dummy.items()}
S = ["Row-wise", "DOI-grouped", "Chronological"]
M = ["Elastic Net", "Random Forest"]
TL = {"PCE": "PCE", "Voc": "$V_{\\mathrm{OC}}$", "Jsc": "$J_{\\mathrm{SC}}$", "FF": "FF"}
r2 = pd.DataFrame(index=[f"{TL[t]} · {m}" for t in C.TARGETS for m in M], columns=S, dtype=float)
sk = r2.copy()
for t in C.TARGETS:
    for m in M:
        for s in S:
            g = p[p.scheme.eq(s) & p.model.eq(m) & p.target.eq(t)]
            d = C.metrics(g.y_true, g.y_pred)
            r2.loc[f"{TL[t]} · {m}", s] = d["R2"]; sk.loc[f"{TL[t]} · {m}", s] = 1 - d["MAE"] / dummy[(s, t)]
inf = pd.read_csv(R / "results/publication_leakage_inflation_repro.csv")

sns.set_theme(style="white", context="paper", font_scale=1.6, rc={"font.family": "DejaVu Sans"})
plt.rcParams.update({"mathtext.fontset": "dejavusans"})
fig1 = plt.figure(figsize=(16.62, 5.84))
gs = fig1.add_gridspec(1, 2, wspace=0.55, left=0.17, right=0.95, top=0.93, bottom=0.14)
axa = fig1.add_subplot(gs[0, 0]); axb = fig1.add_subplot(gs[0, 1])
sns.heatmap(r2, annot=True, fmt=".2f", cmap="RdYlBu", center=0.0, vmin=-0.2, vmax=0.8, linewidths=0.8,
            linecolor="white", cbar_kws={"label": "$R^2$"}, ax=axa, annot_kws={"size": 15})
axa.set_xlabel("Validation scheme"); axa.set_ylabel("Target and model")
sns.heatmap(sk, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=max(0.5, float(np.nanmax(sk.to_numpy()))),
            linewidths=0.8, linecolor="white", cbar_kws={"label": "MAE skill vs dummy"}, ax=axb, annot_kws={"size": 15})
axb.set_xlabel("Validation scheme"); axb.set_ylabel("")
for ax in (axa, axb):
    ax.tick_params(axis="y", rotation=0, length=0); ax.tick_params(axis="x", length=0, labelsize=14)

for l, ax, dx in [("(a)", axa, -0.62), ("(b)", axb, -0.5)]:
    ax.text(dx, 1.0, l, transform=ax.transAxes, fontsize=26, va="bottom", family="Liberation Sans")
fig1.savefig(R / "figures/_fig2_top.png", dpi=330, facecolor="white")
sns.reset_orig()
plt.rcParams.update({"font.family": "Liberation Sans", "font.sans-serif": ["Liberation Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "axes.linewidth": 1.1})
fig2 = plt.figure(figsize=(16.62, 5.84))
gs = fig2.add_gridspec(1, 2, wspace=0.3, left=0.1, right=0.97, top=0.93, bottom=0.15)
axc = fig2.add_subplot(gs[0, 0]); axd = fig2.add_subplot(gs[0, 1])
x = np.arange(4); wd = 0.36
for k, (m, col) in enumerate([("Elastic Net", "#FFCC33"), ("Random Forest", "#EF4040")]):
    d = inf[inf.model.eq(m)].set_index("target").reindex(C.TARGETS)
    v = d.delta_R2_random_minus_grouped.to_numpy()
    axc.bar(x + (k - 0.5) * wd, v, wd, color=col, edgecolor="black", linewidth=0.8, label=m)
    axc.errorbar(x + (k - 0.5) * wd, v, yerr=[v - d.delta_R2_CI_low, d.delta_R2_CI_high - v], fmt="none",
                 ecolor="#2F3A4A", elinewidth=1.2, capsize=4)
axc.set_xticks(x, [TL[t] for t in C.TARGETS], fontsize=19); axc.tick_params(axis="y", labelsize=17)
axc.set_ylim(0, 0.33); axc.set_xlim(-0.6, 3.6)
axc.set_ylabel(r"$\Delta R^2$ (row-wise − DOI-grouped)", fontsize=19); axc.set_xlabel("Prediction target", fontsize=21)
axc.legend(loc="upper left", fontsize=19, frameon=True, fancybox=False, edgecolor="black", handlelength=1.8)
for sp in axc.spines.values(): sp.set_visible(True); sp.set_color("black")
axc.minorticks_on(); axc.tick_params(axis="x", which="minor", bottom=False); axc.tick_params(direction="out", which="both")

edges = [-np.inf, 5, 10, 15, 20, np.inf]
for s, col, lab in [("Row-wise", "#1F6FD6", "Row-wise"), ("DOI-grouped", "#FFCC33", "DOI-grouped"), ("Chronological", "#EF4040", "Chronological")]:
    g = p[p.scheme.eq(s) & p.model.eq("Random Forest") & p.target.eq("PCE")].copy()
    g["b"] = pd.cut(g.y_true, edges)
    c = g.groupby("b", observed=True).agg(meas=("y_true", "mean"), pred=("y_pred", "mean"))
    axd.plot(c.meas, c.pred, "-o", color=col, lw=2.2, ms=11, label=lab)
axd.plot([0, 25], [0, 25], "--", color="black", lw=2, label="Ideal")
axd.set_xlim(0, 25); axd.set_ylim(0, 25)
axd.set_xlabel("Measured PCE (%)", fontsize=21); axd.set_ylabel("Mean predicted PCE (%)", fontsize=21)
axd.tick_params(labelsize=19); axd.minorticks_on()
axd.legend(loc="upper left", fontsize=19, frameon=False)
for sp in axd.spines.values(): sp.set_visible(True); sp.set_color("black")
for ax, l, dx in [(axc, "(c)", -0.2), (axd, "(d)", -0.2)]:
    ax.text(dx, 1.0, l, transform=ax.transAxes, fontsize=26, va="bottom", family="Liberation Sans")
fig2.savefig(R / "figures/_fig2_bottom.png", dpi=330, facecolor="white")
from PIL import Image
a = Image.open(R / "figures/_fig2_top.png"); b = Image.open(R / "figures/_fig2_bottom.png")
out = Image.new("RGB", (a.width, a.height + b.height), "white"); out.paste(a, (0, 0)); out.paste(b, (0, a.height))
out.save(R / "figures/Figure_2.png", dpi=(330, 330))
print(r2.round(2)); print(sk.round(2))
