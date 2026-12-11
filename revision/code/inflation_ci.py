import pandas as pd, numpy as np, common as C, psc_baseline_validation as base
p = pd.read_csv(C.ROOT/"results/preds_baseline.csv.gz")
p = p[p.weighting.eq("Unweighted") & p.scheme.isin(["Row-wise","DOI-grouped"])].copy()
p["scheme"] = p.scheme.map({"Row-wise":"Row-wise random 5-fold","DOI-grouped":"DOI-grouped 5-fold"})
rows=[]
for (s,m,t),g in p.groupby(["scheme","model","target"]):
    d=C.metrics(g.y_true,g.y_pred); rows.append(dict(scheme=s,model=m,target=t,R2=d["R2"],MAE=d["MAE"],RMSE=d["RMSE"]))
summ=pd.DataFrame(rows)
inf = base.publication_leakage_inflation_table(p, summ, C.CONFIG)
inf.to_csv(C.ROOT/"results/publication_leakage_inflation_repro.csv", index=False)
print(inf[["model","target","delta_R2_random_minus_grouped","delta_R2_CI_low","delta_R2_CI_high","MAE_reduction_fraction"]].round(4))
