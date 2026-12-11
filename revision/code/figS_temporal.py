"""New SI figure: sources of high-PCE underprediction and rolling-origin temporal validation."""
import paths
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=paths.RES_S
COL={"Elastic Net":"#4D4D4D","Random Forest":"#2C7FB8","CatBoost":"#D95F02"}
plt.rcParams.update({"font.family":"Liberation Sans","font.size":12,"axes.labelsize":13,"axes.linewidth":1.0,
  "axes.spines.top":False,"axes.spines.right":False,"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans"})
fig,ax=plt.subplots(2,2,figsize=(12.5,9.2),gridspec_kw=dict(hspace=0.55,wspace=0.42))
# (a) dumbbell: chronological vs DOI-grouped bias on identical 529 records
h=pd.read_csv(R+"highpce_decomposition.csv").set_index("model")
rows=[("Elastic Net | Unweighted","Elastic Net (unweighted)","Elastic Net"),("Random Forest | Unweighted","Random Forest (unweighted)","Random Forest"),
      ("Random Forest | Full","Random Forest (full DOI weights)","Random Forest"),("CatBoost | Full","CatBoost (full DOI weights)","CatBoost")]
a=ax[0,0]
for i,(k,lab,fam) in enumerate(rows):
    c,g=h.loc[k,"bias_chronological"],h.loc[k,"bias_DOI_grouped"]
    a.plot([c,g],[i,i],color="#B0B0B0",lw=2,zorder=1)
    a.scatter(c,i,s=70,color=COL[fam],zorder=2,edgecolor="white",linewidth=1.5)
    a.scatter(g,i,s=70,facecolor="white",edgecolor=COL[fam],linewidth=2,zorder=2)
    a.text(-3.85,i,f"{h.loc[k,'temporal_component']:+.2f} ({h.loc[k,'temporal_lo']:+.2f}, {h.loc[k,'temporal_hi']:+.2f})",va="center",fontsize=10.5,color="#333333")
a.set_yticks(range(4),[r[1] for r in rows]); a.set_xlim(-5.6,-2.0)
a.set_xlabel("Mean PCE bias, measured PCE ≥ 20% (pct. points)")
a.scatter([],[],s=60,color="#555555",label="Chronological (train ≤ 2018)"); a.scatter([],[],s=60,facecolor="white",edgecolor="#555555",linewidth=2,label="DOI-grouped CV (same records)")
a.legend(frameon=False,loc="upper center",bbox_to_anchor=(0.35,-0.17),fontsize=10.5,ncol=2,columnspacing=1.0,handletextpad=0.3)
a.set_ylim(3.5,-0.8); a.text(-3.85,-0.55,"Temporal component (95% CI)",fontsize=10.5,color="#333333")
# (b) bias conditional on measured vs predicted PCE (chronological, publication-balanced)
u=pd.read_csv(R+"uq_conditional_calibration.csv")
b=ax[0,1]
mb=["<10","10-15","15-20",">=20"]; pb=["<10","10-15","15-18",">=18"]
for fam,off in [("Random Forest",-0.09),("CatBoost",0.09)]:
    m=u[(u.model==fam)&(u.grouping=="Measured PCE (%) [retrospective]")].set_index("level").loc[mb,"bias"]
    p=u[(u.model==fam)&(u.grouping=="Predicted PCE (%)")].set_index("level").loc[pb,"bias"]
    b.plot(np.arange(4)+off,m,"-o",color=COL[fam],lw=2,ms=7,label=f"{fam}: by measured PCE")
    b.plot(np.arange(4)+off,p,"--s",color=COL[fam],lw=2,ms=7,mfc="white",mew=2,label=f"{fam}: by predicted PCE")
b.axhline(0,color="#555B63",lw=1,ls=":")
b.set_xticks(range(4),["<10","10–15","15–20 / 15–18","≥20 / ≥18"])
b.set_xlabel("PCE bin (%), measured / predicted"); b.set_ylabel("Publication-balanced bias (pct. points)")
b.legend(frameon=False,fontsize=9.5,loc="upper right")
# (c),(d) rolling origin
r=pd.read_csv(R+"rolling_metrics.csv"); r=r[(r.target=="PCE")&(r.weighting=="pub")]
yrs=["test 2016","test 2017","test 2018","test 2019","test 2020-2021"]; xl=["2016","2017","2018","2019","2020–21"]
for fam in ["Elastic Net","Random Forest","CatBoost"]:
    s=r[r.model==fam].set_index("fold").loc[yrs]
    ax[1,0].plot(range(5),s.R2,"-o",color=COL[fam],lw=2,ms=7,label=fam)
    ax[1,1].plot(range(5),s.highPCE_bias,"-o",color=COL[fam],lw=2,ms=7,label=fam)
for a_,yl in [(ax[1,0],"Publication-balanced PCE $R^2$"),(ax[1,1],"Bias, measured PCE ≥ 20% (pct. points)")]:
    a_.set_xticks(range(5),xl); a_.set_xlabel("Test publication year (training: all earlier years)"); a_.set_ylabel(yl)
    a_.legend(frameon=False,fontsize=10.5)
ax[1,1].axhline(0,color="#555B63",lw=1,ls=":"); ax[1,1].set_ylim(-7,0.3)
for a_,l in zip(ax.flat,"abcd"): a_.text(-0.2 if l in "ac" else -0.17,1.08,f"({l})",transform=a_.transAxes,fontsize=15,fontweight="bold")
ax[0,0].text(-0.62,1.08,"",transform=ax[0,0].transAxes)
fig.savefig(paths.FIG_S + "si/Figure_S_temporal.png",dpi=300,bbox_inches="tight"); fig.savefig(paths.FIG_S + "si/Figure_S_temporal.pdf",bbox_inches="tight")
