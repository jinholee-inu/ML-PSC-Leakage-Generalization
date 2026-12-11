"""New SI figure: interventional partial dependence for categorical variables (chronological PCE)."""
import paths
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=paths.RES_S
COL={"Random Forest":"#2C7FB8","CatBoost":"#D95F02"}
plt.rcParams.update({"font.family":"Liberation Sans","font.size":12,"axes.labelsize":12.5,"axes.linewidth":1.0,
  "axes.spines.top":False,"axes.spines.right":False,"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans"})
c=pd.read_csv(R+"categorical_pd_summary.csv"); c=c[c.target=="PCE"]
sup=pd.read_csv(R+"categorical_support.csv"); sup=sup[sup.partition=="train<=2018"].set_index(["variable","stratum","level"]).DOI
panels=[("HTL","nip","HTL, n–i–p devices"),("HTL","pin","HTL, p–i–n devices"),("A-site","Pb-only","A-site family, Pb-only absorbers"),
        ("ETL","nip","ETL, n–i–p devices"),("ETL","pin","ETL, p–i–n devices")]
fig,axs=plt.subplots(2,3,figsize=(16,8.6),gridspec_kw=dict(hspace=0.45,wspace=0.75))
for k,(a,(v,s,title)) in enumerate(zip(axs.flat,panels)):
    d=c[(c.variable==v)&(c.stratum==s)]
    levels=list(dict.fromkeys(d.level)); y=np.arange(len(levels))
    for fam,off in [("Random Forest",-0.14),("CatBoost",0.14)]:
        e=d[d.model==fam].set_index("level").loc[levels]
        a.errorbar(e.diff_vs_ref,y+off,xerr=[e.diff_vs_ref-e.diff_lo,e.diff_hi-e.diff_vs_ref],fmt="o",ms=7,color=COL[fam],capsize=2.5,label=fam)
    a.axvline(0,color="#555B63",lw=1,ls="--")
    lab=[f"{l.replace('TiO2','TiO$_2$').replace('SnO2','SnO$_2$').replace(' | ',' / ')}\n({sup.loc[(v,s,l)]} DOI)" for l in levels]
    lab[0]=lab[0].replace("\n(","\n(reference; ")
    a.set_yticks(y,lab,fontsize=10.5); a.invert_yaxis(); a.set_title(title,fontsize=13,loc="left")
    a.set_xlabel("Change in mean predicted PCE vs reference\n(pct. points)")
    a.text(-0.02,1.1,f"({'abcde'[k]})",transform=a.transAxes,fontsize=15,fontweight="bold",ha="right")
h,l=axs[0,0].get_legend_handles_labels(); axs[1,2].legend(h,l,frameon=False,fontsize=12,loc="upper left",bbox_to_anchor=(0.0,0.95))
axs[1,2].axis("off")
axs[1,2].text(0.0,0.68,"One held-out record per 2019–2021 DOI; the variable is set to\neach level for every record within the stratum, with all other\nencoded inputs unchanged. Error bars: DOI-cluster bootstrap\n95% CIs (1,000 replicates). Counts are historical (≤ 2018)\nDOI groups. Responses are model associations, not causal\neffects; substituted combinations may lie outside observed support.",
    transform=axs[1,2].transAxes,fontsize=10.5,va="top",color="#333333")
fig.savefig(paths.FIG_S + "si/Figure_S_catpd.png",dpi=300,bbox_inches="tight"); fig.savefig(paths.FIG_S + "si/Figure_S_catpd.pdf",bbox_inches="tight")
