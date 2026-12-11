"""Per-publication-year metrics in the chronological holdout (R2-Q1, R3-1)."""
import sys; import paths
import numpy as np, pandas as pd
from common import load_all, eval_weights, metrics, ROOT
f, n, t, meta, split, raw = load_all()
yr = meta.set_index("Ref_ID")["publication_year"]
cb = pd.read_csv(ROOT/"results/preds_cb_repro_chrono.csv.gz"); cb["model"]="CatBoost"
b = pd.read_csv(ROOT/"results/preds_baseline.csv.gz")
b = b[(b.scheme=="Chronological")]
b = b[((b.model=="Random Forest")&(b.weighting.isin(["Unweighted","Full"])))|((b.model=="Elastic Net")&(b.weighting=="Unweighted"))]
b["model"] = b.model+" ("+b.weighting+")"
test = split[split.chronological_role.eq("test_2019_onward")]
ref = test.Ref_ID.to_numpy()
rows=[]
def add(df, name):
    for tg, g in df.groupby("target"):
        g = g.copy()
        if "Ref_ID" not in g: g["Ref_ID"]=ref
        g["year"]=g.Ref_ID.map(yr).to_numpy()
        g["doi"]=meta.set_index("Ref_ID").loc[g.Ref_ID,"doi_norm"].to_numpy()
        for y, gg in list(g.groupby("year"))+[("2020-2021", g[g.year>=2020]), ("All", g)]:
            for wn in ["device","pub"]:
                w = eval_weights(gg.doi.to_numpy(), wn)
                m = metrics(gg.y_true.to_numpy(), gg.y_pred.to_numpy(), w)
                rows.append(dict(model=name,target=tg,year=str(y),weighting=wn,n=len(gg),n_doi=gg.doi.nunique(),**m))
add(cb,"CatBoost (Full)")
tidx = np.flatnonzero(split.chronological_role.eq("test_2019_onward").to_numpy())
for mname, g in b.groupby("model"):
    for tg, gg in g.groupby("target"):
        assert np.allclose(gg.y_true.to_numpy(), t[tg].to_numpy()[tidx]), (mname, tg)
    add(g[["target","y_true","y_pred"]].reset_index(drop=True), mname)
out = pd.DataFrame(rows); out.to_csv(ROOT/"results/chrono_per_year.csv", index=False)
print(out[out.target=="PCE"].round(3).to_string())

# Paired DOI-cluster bootstrap on the 2019 and 2020-2021 subsets: CatBoost vs comparators (PCE).
from common import paired_bootstrap
pc = cb[cb.target=="PCE"].reset_index(drop=True)
wide = pd.DataFrame({"doi_norm": pc.doi_norm, "y_true": pc.y_true, "CatBoost": pc.y_pred,
                     "year": pc.Ref_ID.map(yr).to_numpy()})
for mname, g in b[b.target=="PCE"].groupby("model"):
    g = g.reset_index(drop=True); assert np.allclose(g.y_true, wide.y_true)
    wide[mname] = g.y_pred.to_numpy()
comps = [c for c in wide.columns if c not in ("doi_norm","y_true","CatBoost","year")]
rows=[]
for sub, mask in [("2019", wide.year==2019), ("2020-2021", wide.year>=2020), ("All", wide.year>0)]:
    d = wide[mask].reset_index(drop=True)
    for lens in ["device","pub"]:
        bs = paired_bootstrap(d, ["CatBoost"]+comps, lens=lens)
        for i,c in enumerate(comps, start=1):
            for j,mn in enumerate(["R2","MAE","bias"]):
                diff = bs[:,0,j]-bs[:,i,j]
                rows.append(dict(subset=sub,weighting=lens,comparator=c,metric=mn,
                                 diff_mean=diff.mean(),lo=np.percentile(diff,2.5),hi=np.percentile(diff,97.5)))
o = pd.DataFrame(rows); o.to_csv(ROOT/"results/chrono_per_year_paired.csv", index=False)
print(o[o.metric!="bias"].round(3).to_string())
