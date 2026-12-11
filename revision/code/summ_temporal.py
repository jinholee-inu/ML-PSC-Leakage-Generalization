import numpy as np, pandas as pd, common as C
R=C.ROOT
ro=pd.read_csv(R/"results/preds_rolling.csv.gz")
rows=[]
for (sc,fo,m,t),g in ro.groupby(["scheme","fold","model","target"]):
    for lens in ["device","pub"]:
        w=C.eval_weights(g.doi_norm.to_numpy(),lens); mm=C.metrics(g.y_true,g.y_pred,w)
        hi=g.y_true>=20
        rows.append(dict(scheme=sc,fold=fo,model=m,target=t,weighting=lens,n=len(g),n_doi=g.doi_norm.nunique(),**mm,
                         highPCE_bias=(g.y_pred-g.y_true)[hi].mean() if hi.any() else np.nan))
O=pd.DataFrame(rows); O.to_csv(R/"results/rolling_metrics.csv",index=False)
pd.set_option("display.width",250)
print(O[(O.target=="PCE")&(O.weighting=="pub")].round(3).to_string())
# paired CatBoost vs RF and EN per rolling fold (PCE, pub)
pr=[]
for (sc,fo),g in ro[ro.target=="PCE"].groupby(["scheme","fold"]):
    W=g.pivot_table(index=["Ref_ID","doi_norm","y_true"],columns="model",values="y_pred").reset_index()
    ms=[c for c in W.columns if c not in("Ref_ID","doi_norm","y_true")]
    ref=[c for c in ms if c.startswith("CatBoost")][0]; oth=[c for c in ms if c!=ref]
    for lens in ["device","pub"]:
        bs=C.paired_bootstrap(W,[ref]+oth,lens=lens)
        for i,c in enumerate(oth,1):
            for j,mn in enumerate(["R2","MAE"]):
                d=bs[:,0,j]-bs[:,i,j]; pr.append(dict(scheme=sc,fold=fo,weighting=lens,comparator=c,metric=mn,cb_minus=d.mean(),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
P=pd.DataFrame(pr); P.to_csv(R/"results/rolling_paired.csv",index=False); print(P[P.weighting=="pub"].round(3).to_string())
rg=pd.read_csv(R/"results/preds_recipe_grouped.csv.gz")
print("recipe models:",rg.model.unique())
rows=[]
for (m,t),g in rg.groupby(["model","target"]):
    for lens in ["device","pub"]:
        w=C.eval_weights(g.doi_norm.to_numpy(),lens); rows.append(dict(model=m,target=t,weighting=lens,**C.metrics(g.y_true,g.y_pred,w)))
Q=pd.DataFrame(rows); Q.to_csv(R/"results/recipe_grouped_metrics.csv",index=False); print(Q.round(3).to_string())
