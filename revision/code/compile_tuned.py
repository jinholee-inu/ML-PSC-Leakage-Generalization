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
ref="CatBoost (original 3-candidate search)"
rows=[]; prow=[]
for sc in ["Chronological","DOI-grouped"]:
    nexp = 9116 if sc=="Chronological" else 33175
    for tg in C.TARGETS:
        Q=P[(P.scheme==sc)&(P.target==tg)]
        labs=[l for l in Q.label.unique() if Q[Q.label==l].Ref_ID.nunique()==nexp]
        W=Q[Q.label.isin(labs)].pivot_table(index=["Ref_ID","doi_norm","y_true"],columns="label",values="y_pred").reset_index()
        assert len(W)==nexp
        for lens in ["device","pub"]:
            w=C.eval_weights(W.doi_norm.to_numpy(),lens)
            for l in labs:
                m=C.metrics(W.y_true,W[l],w)
                hi=W.y_true>=20
                rows.append(dict(scheme=sc,target=tg,weighting=lens,label=l,**m,
                    max_pred=W[l].max(), highPCE_bias=(W[l]-W.y_true)[hi].mean() if tg=="PCE" else np.nan))
            if ref in labs:
                others=[l for l in labs if l!=ref]
                bs=C.paired_bootstrap(W,[ref]+others,lens=lens)
                for i,l in enumerate(others,1):
                    for j,mn in enumerate(["R2","MAE","bias"]):
                        d=bs[:,i,j]-bs[:,0,j]
                        prow.append(dict(scheme=sc,target=tg,weighting=lens,label=l,metric=mn,
                            diff_vs_CatBoost=d.mean(),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
M=pd.DataFrame(rows); D=pd.DataFrame(prow)
M.to_csv(R/"results/model_comparison_metrics.csv",index=False); D.to_csv(R/"results/model_comparison_paired.csv",index=False)
pd.set_option("display.width",250)
print(M[(M.target=="PCE")].round(3).to_string())
print(D[(D.target=="PCE")&(D.metric!="bias")].round(3).to_string())
