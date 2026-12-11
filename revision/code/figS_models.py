"""SI Figure S13: equal-budget model comparison, PCE R2 difference vs original CatBoost (95% DOI-cluster bootstrap CI)."""
import paths
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=paths.RES_S
plt.rcParams.update({"font.family":"Liberation Sans","font.size":12,"axes.labelsize":13,"axes.linewidth":1.0,
  "axes.spines.top":False,"axes.spines.right":False})
COL={"Elastic Net":"#4D4D4D","Random Forest":"#2C7FB8","CatBoost":"#D95F02","XGBoost":"#7570B3","LightGBM":"#1B9E77","MLP":"#A6761D"}
ORDER=["Elastic Net (unweighted, original)","Random Forest (unweighted, original)","Random Forest (full DOI weights, original)",
       "Random Forest (tuned)","CatBoost (tuned)","XGBoost (tuned)","LightGBM (tuned)","MLP (tuned)"]
P=pd.read_csv(R+"model_comparison_paired.csv"); M=pd.read_csv(R+"model_comparison_metrics.csv")
P=P[(P.target=="PCE")&(P.metric=="R2")]
panels=[("Chronological","device","(a) Chronological holdout, device-level"),("DOI-grouped","pub","(b) DOI-grouped CV, publication-balanced")]
fig,ax=plt.subplots(1,2,figsize=(12.5,5.2),sharey=True,gridspec_kw=dict(wspace=0.08))
for a,(sc,w,title) in zip(ax,panels):
    d=P[(P.scheme==sc)&(P.weighting==w)].set_index("label")
    ref=M[(M.scheme==sc)&(M.target=="PCE")&(M.weighting==w)&(M.label=="CatBoost (original 3-candidate search)")].R2
    for i,l in enumerate(ORDER):
        if l not in d.index: a.text(0,i,"pending",ha="center",va="center",fontsize=10,color="#888888"); continue
        fam=l.split(" (")[0]; r=d.loc[l]
        a.plot([r.lo,r.hi],[i,i],color=COL[fam],lw=2.2,solid_capstyle="round")
        a.scatter(r.diff_vs_CatBoost,i,s=64,color=COL[fam],edgecolor="white",linewidth=1.5,zorder=3)
    a.axvline(0,color="#888888",lw=1,ls="--")
    a.set_title(title+(f"\nreference: original CatBoost, R$^2$ = {ref.iloc[0]:.3f}" if len(ref) else ""),loc="left",fontsize=13)
    a.set_xlabel("PCE R$^2$ difference vs original CatBoost")
ax[0].set_yticks(range(len(ORDER)),ORDER); ax[0].set_ylim(len(ORDER)-0.5,-0.5)
fig.savefig(paths.FIG_S + "si/Figure_S_models.png",dpi=300,bbox_inches="tight"); fig.savefig(paths.FIG_S + "si/Figure_S_models.pdf",bbox_inches="tight")
print("ok")
