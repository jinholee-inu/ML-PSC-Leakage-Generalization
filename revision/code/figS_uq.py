"""New SI figure: conditional coverage, subgroup selective prediction, and screening use of intervals (chronological PCE)."""
import paths
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=paths.RES_S
COL={"Random Forest":"#2C7FB8","CatBoost":"#D95F02"}
plt.rcParams.update({"font.family":"Liberation Sans","font.size":12,"axes.labelsize":13,"axes.linewidth":1.0,
  "axes.spines.top":False,"axes.spines.right":False,"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans"})
fig=plt.figure(figsize=(15.5,6.6)); gs=fig.add_gridspec(1,3,width_ratios=[1.35,1,1],wspace=0.62)
ax=[fig.add_subplot(gs[i]) for i in range(3)]
u=pd.read_csv(R+"uq_conditional_calibration.csv")
rows=[("All","all","All future records"),("Predicted PCE (%)","<10","Predicted PCE < 10%"),("Predicted PCE (%)","10-15","Predicted PCE 10–15%"),
      ("Predicted PCE (%)","15-18","Predicted PCE 15–18%"),("Predicted PCE (%)",">=18","Predicted PCE ≥ 18%"),
      ("Domain historical support",">=100 DOI","Domain support ≥ 100 DOI"),("Domain historical support","20-99 DOI","Domain support 20–99 DOI"),
      ("Domain historical support","<20 DOI","Domain support < 20 DOI"),("Formula novelty","unseen formula","Unseen exact formula"),
      ("B-site domain","Sn (no Pb)","Sn-only"),("B-site domain","Pb+Sn","Mixed Pb–Sn"),
      ("Measured PCE (%) [retrospective]",">=20","Measured PCE ≥ 20% (retrospective)")]
a=ax[0]
for fam,off in [("Random Forest",-0.17),("CatBoost",0.17)]:
    d=u[u.model==fam].set_index(["grouping","level"])
    for i,(g,l,_) in enumerate(rows):
        r=d.loc[(g,l)]
        a.errorbar(r.cov95,i+off,xerr=[[r.cov95-r.cov95_lo],[r.cov95_hi-r.cov95]],fmt="o",color=COL[fam],ms=6,capsize=2.5,elinewidth=1.2,label=fam if i==0 else None)
a.axvline(0.95,color="#555B63",ls="--",lw=1)
a.set_yticks(range(len(rows)),[r[2] for r in rows]); a.set_ylim(len(rows)-0.4,-0.6)
for y in (0.5,4.5,7.5,10.5): a.axhline(y,color="#DDDDDD",lw=0.8)
a.set_xlabel("Publication-balanced 95% interval coverage"); a.legend(frameon=False,loc="lower left",bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=10.5)
# (b) selective prediction at 50% retention
s=pd.read_csv(R+"uq_selective_subgroups.csv"); s=s[s.retained==0.5]
subs=["All","Predicted PCE >=15%","Domain support <100 DOI","Mixed Pb-Sn","Measured PCE >=20% [retrospective]"]
lab=["All","Predicted PCE ≥ 15%","Domain support\n< 100 DOI","Mixed Pb–Sn","Measured PCE ≥ 20%\n(retrospective)"]
b=ax[1]; y=np.arange(len(subs))
for fam,off in [("Random Forest",-0.2),("CatBoost",0.2)]:
    v=s[s.model==fam].set_index("subset").loc[subs,"MAE_change_vs_full_%"]
    b.barh(y+off,v,height=0.38,color=COL[fam],label=fam)
b.axvline(0,color="#333333",lw=0.8); b.set_yticks(y,lab); b.invert_yaxis()
b.set_xlabel("Change in publication-balanced MAE (%)\nretaining the 50% least uncertain predictions"); b.legend(frameon=False,fontsize=10.5,loc="lower left")
# (c) screening for measured PCE >= 20%
c=ax[2]; sc=pd.read_csv(R+"uq_screening.csv"); sc=sc[sc.flagged_frac.notna()&(sc.flagged>0)]
mk={"point >= 18":"s","point >= 17":"D","upper90 >= 20":"o","upper95 >= 20":"^"}
nm={"point >= 18":"point ≥ 18%","point >= 17":"point ≥ 17%","upper90 >= 20":"90% upper ≥ 20%","upper95 >= 20":"95% upper ≥ 20%"}
for fam in COL:
    d=sc[sc.model==fam]
    c.plot(d.flagged_frac*100,d.recall*100,color=COL[fam],lw=1,alpha=0.5)
    for _,r in d.iterrows():
        if r.rule in mk: c.scatter(r.flagged_frac*100,r.recall*100,marker=mk[r.rule],s=60,color=COL[fam],zorder=3)
for r,m in mk.items(): c.scatter([],[],marker=m,color="#666666",s=50,label=nm[r])
for fam in COL: c.plot([],[],color=COL[fam],lw=3,label=fam)
c.set_xlabel("Future records flagged (%)"); c.set_ylabel("Recall of measured PCE ≥ 20% (%)")
c.set_xlim(0,72); c.set_ylim(0,102); c.legend(frameon=False,fontsize=10,loc="lower right")
for a_,l,x in zip(ax,"abc",(-0.62,-0.5,-0.2)): a_.text(x,1.06,f"({l})",transform=a_.transAxes,fontsize=15,fontweight="bold")
fig.savefig(paths.FIG_S + "si/Figure_S_uq.png",dpi=300,bbox_inches="tight"); fig.savefig(paths.FIG_S + "si/Figure_S_uq.pdf",bbox_inches="tight")
