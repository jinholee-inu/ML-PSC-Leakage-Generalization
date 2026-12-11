"""Protocol B.3: separate sample weighting from target-standardisation statistics (chronological)."""
import re
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import common as C
import catboost_recency_analysis as CR

feat, num, tgt, meta, split, raw = C.load_all()
cfg = C.CONFIG
scheme, fold, off, tr, te = [p for p in C.partitions(split) if p[0] == "Chronological"][0]
xtr, xte, _, _ = C.encode(feat, num, tr, te, key=f"{scheme}_{fold}")
Y = tgt.to_numpy(float)
ytr = tgt.iloc[tr].to_numpy(float)  # identical construction to the original pipeline
wfull = C.doi_weights(meta.doi_norm.iloc[tr].reset_index(drop=True), 1.0)
one = np.ones(len(tr))
cb_cand = next(c for c in CR.CB_CANDIDATES if c["candidate"] == "depth6_lr0.10_l2-20")
out = []
for wname, w in [("none", one), ("full", wfull)]:
    for sname, sw in [("unweighted", one), ("weighted", wfull)]:
        m, s = C.weighted_loc_scale(ytr, sw)
        ys = (ytr - m) / s
        rf = RandomForestRegressor(n_estimators=120, max_features=0.35, min_samples_leaf=2, max_samples=0.8,
                                   bootstrap=True, random_state=cfg.seed + 2019, n_jobs=-1)
        rf.fit(xtr, ys, sample_weight=None if wname == "none" else w)
        preds = {"Random Forest": rf.predict(xte) * s + m}
        cb = CR.catboost_model(cb_cand, cfg.seed + 2019, 446)
        from catboost import Pool
        cb.fit(Pool(xtr, label=ys, weight=w))
        preds["CatBoost"] = cb.predict(xte) * s + m
        for mo, P in preds.items():
            for j, t in enumerate(C.TARGETS):
                out.append(pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(),
                                         "model": mo, "sample_weights": wname, "target_scaling": sname, "target": t,
                                         "y_true": Y[te, j], "y_pred": P[:, j]}))
        print(wname, sname, flush=True)
o = pd.concat(out)
# the full/weighted arm must reproduce the archived predictions exactly
b = pd.read_csv(C.ROOT / "results/preds_baseline.csv.gz")
rf_arch = b[(b.scheme == "Chronological") & (b.model == "Random Forest") & (b.weighting == "Full") & (b.target == "PCE")].y_pred.to_numpy()
cb_arch = pd.read_csv(C.ROOT / "results/preds_cb_repro_chrono.csv.gz").query("target == 'PCE'").y_pred.to_numpy()
q = o[(o.sample_weights == "full") & (o.target_scaling == "weighted") & (o.target == "PCE")]
print("max |RF - archive|", abs(q[q.model == "Random Forest"].y_pred.to_numpy() - rf_arch).max(),
      "max |CB - archive|", abs(q[q.model == "CatBoost"].y_pred.to_numpy() - cb_arch).max())
o.to_csv(C.ROOT / "results/preds_weight_scale.csv.gz", index=False)
for (mo, w, s), g in o[o.target.eq("PCE")].groupby(["model", "sample_weights", "target_scaling"]):
    d = C.metrics(g.y_true, g.y_pred); h = g[g.y_true >= 20]
    print(mo, w, s, round(d["R2"], 4), round(d["MAE"], 4), round((h.y_pred - h.y_true).mean(), 3))
