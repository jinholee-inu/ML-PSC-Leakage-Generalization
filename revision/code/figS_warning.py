"""New SI figure: robustness of the mixed Pb-Sn warning policy and its CatBoost re-estimation."""
import paths
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=paths.RES_S; SEED=20260826
plt.rcParams.update({"font.family":"Liberation Sans","font.size":12,"axes.labelsize":12.5,"axes.linewidth":1.0,
  "axes.spines.top":False,"axes.spines.right":False,"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans"})
o=pd.read_csv(R+"warning_sensitivity_oneway.csv")
T=["PCE","Voc","Jsc","FF"]; TL=["PCE","$V_{\\mathrm{OC}}$","$J_{\\mathrm{SC}}$","FF"]
var=list(dict.fromkeys(o.variant))
VL={"locked":"Locked policy","Green DOI >= 25":"Green eligibility ≥ 25 DOI","Green DOI >= 50":"Green eligibility ≥ 50 DOI",
    "Green DOI >= 57":"Green eligibility ≥ 57 DOI","Green DOI >= 75":"Green eligibility ≥ 75 DOI","Green DOI >= 150":"Green eligibility ≥ 150 DOI",
    "OOD Red >= P90":"OOD Red at ≥ P90","OOD Red >= P99":"OOD Red at ≥ P99","Interval Red >= 2.0x":"Interval Red at ≥ 2.0× floor",
    "Interval Red >= 3.0x":"Interval Red at ≥ 3.0× floor","Cell Red < 3 DOI":"Cell Red at < 3 DOI","Cell Red < 10 DOI":"Cell Red at < 10 DOI",
    "No model-support OOD trigger":"No model-support OOD trigger"}
fig=plt.figure(figsize=(17,7.2)); gs=fig.add_gridspec(1,3,width_ratios=[1.0,0.8,0.62],wspace=0.32)
a=fig.add_subplot(gs[0]); M=o.pivot(index="variant",columns="target",values="changed_vs_locked").loc[var,T]
im=a.imshow(M.to_numpy(),cmap="Blues",vmin=0,vmax=98,aspect="auto")
for i in range(M.shape[0]):
    for j in range(4):
        v=int(M.iat[i,j]); a.text(j,i,str(v),ha="center",va="center",fontsize=10.5,color="white" if v>55 else "#222222")
a.set_xticks(range(4),TL); a.set_yticks(range(len(var)),[VL[v] for v in var],fontsize=10.5)
a.set_title("Records changing tier vs locked policy (n = 98)",fontsize=12,loc="left"); a.tick_params(length=0)
for s in a.spines.values(): s.set_visible(False)
b=fig.add_subplot(gs[1]); d=o[o.target=="PCE"].set_index("variant").loc[var]
y=np.arange(len(var)); ok=d.ratio.notna()
b.errorbar(d.ratio[ok],y[ok],xerr=[(d.ratio-d.ratio_lo)[ok],(d.ratio_hi-d.ratio)[ok]],fmt="o",color="#C00E0E",ms=7,capsize=3)
b.set_xlim(0.6,2.6); b.axvline(1,color="#555B63",ls="--",lw=1); b.set_yticks(y,[]); b.set_ylim(len(var)-0.5,-0.5)
for i in np.flatnonzero(~ok.to_numpy()): b.text(1.02,i,"not estimated (Amber records from one DOI)",va="center",fontsize=10,color="#555555")
b.set_xlabel("PCE Red-to-Amber publication-balanced\nMAE ratio (95% CI)")
# (c) CatBoost re-estimated policy
c=fig.add_subplot(gs[2]); p=pd.read_csv(R+"cb_policy_assignments.csv")
def pubmae(df):
    w=1/df.doi_norm.map(df.doi_norm.value_counts()); return np.average(df.abs_err,weights=w)
def ratio(df,col): return pubmae(df[df[col]=="Red"])/pubmae(df[df[col]=="Amber"])
dois=p.doi_norm.unique(); rng=np.random.default_rng(SEED); res={"rf_tier":[],"cb_tier":[]}
g={k:v for k,v in p.groupby("doi_norm")}
for _ in range(1000):
    s=rng.choice(dois,len(dois)); bs=pd.concat([g[k].assign(doi_norm=f"{k}#{i}") for i,k in enumerate(s)])
    for col in res:
        try: res[col].append(ratio(bs,col))
        except ZeroDivisionError: pass
pt={col:ratio(p,col) for col in res}
print({k:(round(pt[k],3),np.round(np.nanpercentile(res[k],[2.5,97.5]),3)) for k in res})
X=pd.crosstab(p.rf_tier,p.cb_tier).reindex(index=["Amber","Red"],columns=["Amber","Red"],fill_value=0)
c.imshow(X.to_numpy(),cmap="Oranges",vmin=0,vmax=60)
for i in range(2):
    for j in range(2): c.text(j,i,str(X.iat[i,j]),ha="center",va="center",fontsize=16,color="white" if X.iat[i,j]>35 else "#222222")
c.set_xticks([0,1],["Amber","Red"]); c.set_yticks([0,1],["Amber","Red"]); c.set_xlabel("CatBoost re-estimated tier"); c.set_ylabel("Locked Random Forest tier")
c.set_title("PCE tiers (98 future records)",fontsize=12,loc="left"); c.tick_params(length=0)
for s in c.spines.values(): s.set_visible(False)
lo,hi=np.nanpercentile(res["cb_tier"],[2.5,97.5])
c.text(0.5,-0.42,f"CatBoost Red/Amber MAE ratio {pt['cb_tier']:.2f} (95% CI {lo:.2f}–{hi:.2f})",transform=c.transAxes,ha="center",fontsize=10.5)
for ax_,l,x in [(a,"a",-0.62),(b,"b",-0.05),(c,"c",-0.42)]: ax_.text(x,1.04,f"({l})",transform=ax_.transAxes,fontsize=15,fontweight="bold")
fig.savefig(paths.FIG_S + "si/Figure_S_warning.png",dpi=300,bbox_inches="tight"); fig.savefig(paths.FIG_S + "si/Figure_S_warning.pdf",bbox_inches="tight")
pd.DataFrame([dict(policy=k,ratio=pt[k],lo=np.nanpercentile(res[k],2.5),hi=np.nanpercentile(res[k],97.5)) for k in res]).to_csv(R+"cb_policy_ratio_ci.csv",index=False)
