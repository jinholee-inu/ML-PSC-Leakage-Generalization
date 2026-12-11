"""Step 1: refit original EN/RF baselines on the frozen splits and save predictions."""
import re, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, GroupKFold
import common as C

feat, num, tgt, meta, split, raw = C.load_all()
cfg = C.CONFIG

# 0. Confirm the frozen manifest is exactly what the original code generates.
kf = KFold(n_splits=5, shuffle=True, random_state=cfg.seed)
rr = np.zeros(len(meta), int)
for k, (_, te) in enumerate(kf.split(feat), 1):
    rr[te] = k
gk = GroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
gg = np.zeros(len(meta), int)
for k, (_, te) in enumerate(gk.split(feat, groups=meta["doi_norm"]), 1):
    gg[te] = k
print("row folds match manifest:", (rr == split["row_random_fold"].to_numpy()).all())
print("grouped folds match manifest:", (gg == split["grouped_fold"].to_numpy()).all())

rows = []
variants = {"Unweighted": 0.0, "Tempered": 0.5, "Full": 1.0}
for scheme, fold, off, tr, te in C.partitions(split, which=("row", "grouped", "chrono")):
    t0 = time.time()
    xtr, xte, names, _ = C.encode(feat, num, tr, te, key=f"{scheme}_{fold}")
    ytr = tgt.iloc[tr].to_numpy(float)
    yte = tgt.iloc[te].to_numpy(float)
    dois = meta.iloc[tr]["doi_norm"].reset_index(drop=True)
    for wname, ex in variants.items():
        if scheme == "Row-wise" and wname != "Unweighted":
            continue
        w = np.ones(len(tr)) if ex == 0 else C.doi_weights(dois, ex)
        if ex == 0:
            m = ytr.mean(0); s = ytr.std(0); s = np.where(s > 0, s, 1)
        else:
            m, s = C.weighted_loc_scale(ytr, w)
        ys = (ytr - m) / s
        preds = {}
        if wname == "Unweighted" or scheme != "Row-wise":
            en = []
            for j in range(4):
                e = ElasticNet(alpha=cfg.elastic_alpha, l1_ratio=cfg.elastic_l1_ratio,
                               max_iter=cfg.elastic_max_iter, tol=cfg.elastic_tolerance,
                               selection="cyclic", random_state=cfg.seed + j)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    e.fit(xtr.astype(np.float64), ys[:, j], sample_weight=None if ex == 0 else w)
                en.append(e.predict(xte.astype(np.float64)) * s[j] + m[j])
            preds["Elastic Net"] = np.column_stack(en)
        rf = RandomForestRegressor(n_estimators=cfg.rf_estimators, max_features=cfg.rf_max_features,
                                   min_samples_leaf=cfg.rf_min_samples_leaf, max_samples=cfg.rf_max_samples,
                                   bootstrap=True, random_state=cfg.seed + int(re.sub(r"\D", "", fold) or 0),
                                   n_jobs=-1)
        rf.fit(xtr, ys, sample_weight=None if ex == 0 else w)
        preds["Random Forest"] = rf.predict(xte) * s + m
        for model, P in preds.items():
            for j, t in enumerate(C.TARGETS):
                rows.append(pd.DataFrame({"Ref_ID": meta["Ref_ID"].iloc[te].to_numpy(),
                                          "doi_norm": meta["doi_norm"].iloc[te].to_numpy(),
                                          "publication_year": meta["publication_year"].iloc[te].to_numpy(),
                                          "scheme": scheme, "fold": fold, "weighting": wname,
                                          "model": model, "target": t,
                                          "y_true": yte[:, j], "y_pred": P[:, j]}))
    print(scheme, fold, xtr.shape, f"{time.time()-t0:.0f}s", flush=True)

pred = pd.concat(rows, ignore_index=True)
C.ROOT.joinpath("results").mkdir(exist_ok=True)
pred.to_csv(C.ROOT / "results/preds_baseline.csv.gz", index=False)
print("saved", len(pred))
