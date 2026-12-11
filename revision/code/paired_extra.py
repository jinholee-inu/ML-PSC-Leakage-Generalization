"""Protocol A: equal-budget model comparison (chronological holdout + pooled DOI-grouped CV)."""
import numpy as np, pandas as pd
import common as C
R = C.ROOT
f, n, t, meta, split, raw = C.load_all()
idmap = meta.set_index("Ref_ID")
def frame_baseline(model, weighting):
    b = pd.read_csv(R/"results/preds_baseline.csv.gz")
    b = b[(b.model==model)&(b.weighting==weighting)&b.scheme.isin(["Chronological","DOI-grouped"])].copy()
    out=[]
    for (sc,fo,tg), g in b.groupby(["scheme","fold","target"], sort=False):
        if sc=="Chronological": idx=np.flatnonzero(split.chronological_role.eq("test_2019_onward"))
        else: idx=np.flatnonzero(split.grouped_fold.eq(int(fo.split("_")[1])))
        assert np.allclose(g.y_true.to_numpy(), t[tg].to_numpy()[idx])
        g=g.copy(); g["Ref_ID"]=meta.Ref_ID.to_numpy()[idx]; out.append(g)
    o=pd.concat(out); o["label"]=f"{model} ({'full DOI weights' if weighting=='Full' else weighting.lower()}, original)"; return o
frames=[frame_baseline("Elastic Net","Unweighted"), frame_baseline("Random Forest","Unweighted"), frame_baseline("Random Forest","Full")]
cbc=pd.read_csv(R/"results/preds_cb_repro_chrono.csv.gz"); cbg=pd.read_csv(R/"results/preds_cb_repro_grouped.csv.gz")
cbo=pd.concat([cbc,cbg]); cbo["label"]="CatBoost (original 3-candidate search)"; frames.append(cbo)
for fam in ["CatBoost","RandomForest","XGBoost","LightGBM","MLP"]:
    fs=sorted((R/"results/tuning").glob(f"pred_{fam}_*.csv.gz"))
    if not fs: continue
    d=pd.concat([pd.read_csv(x) for x in fs]); d["label"]=d.model.iloc[0]
    d=d[d.scheme.isin(["Chronological","DOI-grouped"])]; frames.append(d)
P=pd.concat([x[["Ref_ID","scheme","fold","label","target","y_true","y_pred"]] for x in frames],ignore_index=True)
P["doi_norm"]=idmap.loc[P.Ref_ID,"doi_norm"].to_numpy()
pairs=[("CatBoost (tuned)","Random Forest (tuned)"),("Random Forest (full DOI weights, original)","Random Forest (tuned)"),
       ("CatBoost (tuned)","XGBoost (tuned)"),("CatBoost (tuned)","LightGBM (tuned)"),("CatBoost (original 3-candidate search)","Random Forest (tuned)")]
out=[]
for sc in ["Chronological","DOI-grouped"]:
    Q=P[(P.scheme==sc)&(P.target=="PCE")]
    W=Q.pivot_table(index=["Ref_ID","doi_norm","y_true"],columns="label",values="y_pred").reset_index()
    for lens in ["device","pub"]:
        for a,b in pairs:
            bs=C.paired_bootstrap(W,[a,b],lens=lens)
            w=C.eval_weights(W.doi_norm.to_numpy(),lens)
            pa=C.metrics(W.y_true,W[a],w); pb=C.metrics(W.y_true,W[b],w)
            d=bs[:,1,0]-bs[:,0,0]
            out.append(dict(scheme=sc,lens=lens,ref=a,comp=b,dR2_point=pb["R2"]-pa["R2"],boot_mean=d.mean(),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
O=pd.DataFrame(out); O.to_csv(R/"results/model_comparison_paired_extra.csv",index=False)
pd.set_option("display.width",250); print(O.round(4).to_string())
