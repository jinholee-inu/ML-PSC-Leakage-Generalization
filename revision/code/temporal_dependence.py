"""Protocol F: temporal representativeness and coarser dependence grouping.

1. Rolling-origin transfers with original fixed settings (EN, RF, CatBoost; full inverse-DOI
   weights): train <= Y, test Y+1 for Y = 2015..2018, and train <= 2019, test 2020-2021.
2. Recipe-linked grouped CV: DOIs that share an identical device recipe (all predictor
   fields identical) are merged into one group (union-find); 5-fold GroupKFold; RF and CatBoost.
"""
import sys, warnings
import numpy as np, pandas as pd
from catboost import Pool
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold
import common as C
import psc_baseline_validation as base
import catboost_recency_analysis as CR

feat, num, tgt, meta, split, raw = C.load_all()
cfg = C.CONFIG
Y = tgt.to_numpy(float)
yr = meta.publication_year.to_numpy()
cand = next(c for c in CR.CB_CANDIDATES if c["candidate"] == "depth6_lr0.10_l2-20")
part = sys.argv[1] if len(sys.argv) > 1 else "both"


def fit_all(tr, te, off, key, models=("Elastic Net", "Random Forest", "CatBoost")):
    xtr, xte, _, _ = C.encode(feat, num, tr, te, key=key)
    w = C.doi_weights(meta.doi_norm.iloc[tr].reset_index(drop=True), 1.0)
    m, s = C.weighted_loc_scale(Y[tr], w); ys = (Y[tr] - m) / s
    P = {}
    if "Elastic Net" in models:
        cols = []
        for j in range(4):
            e = ElasticNet(alpha=cfg.elastic_alpha, l1_ratio=cfg.elastic_l1_ratio, max_iter=cfg.elastic_max_iter,
                           tol=cfg.elastic_tolerance, selection="cyclic", random_state=cfg.seed + j)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); e.fit(xtr.astype(np.float64), ys[:, j], sample_weight=w)
            cols.append(e.predict(xte.astype(np.float64)))
        P["Elastic Net"] = np.column_stack(cols) * s + m
    rf = RandomForestRegressor(n_estimators=120, max_features=0.35, min_samples_leaf=2, max_samples=0.8,
                               bootstrap=True, random_state=cfg.seed + off, n_jobs=-1).fit(xtr, ys, sample_weight=w)
    P["Random Forest"] = rf.predict(xte) * s + m
    cb = CR.catboost_model(cand, cfg.seed + off, 446); cb.fit(Pool(xtr, label=ys, weight=w))
    P["CatBoost"] = cb.predict(xte) * s + m
    return P


def frame(P, te, scheme, fold):
    out = []
    for mo, p in P.items():
        for j, t in enumerate(C.TARGETS):
            out.append(pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(),
                                     "publication_year": yr[te], "scheme": scheme, "fold": fold, "model": mo, "target": t,
                                     "y_true": Y[te, j], "y_pred": p[:, j]}))
    return pd.concat(out)


if part in ("both", "rolling"):
    res = []
    for cut in [2015, 2016, 2017, 2018, 2019]:
        tr = np.flatnonzero(yr <= cut)
        te = np.flatnonzero((yr == cut + 1) if cut < 2019 else (yr >= 2020))
        P = fit_all(tr, te, cut + 1, f"rolling_{cut}")
        res.append(frame(P, te, f"Rolling: train<={cut}", f"test {cut+1}" if cut < 2019 else "test 2020-2021"))
        print("rolling", cut, len(tr), len(te), flush=True)
    pd.concat(res).to_csv(C.ROOT / "results/preds_rolling.csv.gz", index=False)

if part in ("both", "recipe"):
    cols = [c for c in base.RAW_REQUIRED if c not in ("Ref_ID", "Ref_DOI_number", "Ref_publication_date")
            and c not in [v[0] for v in base.TARGETS.values()]]
    sig = raw[cols].astype(str).agg("|".join, axis=1)
    parent = {d: d for d in meta.doi_norm.unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for _, ds in pd.DataFrame({"s": sig, "d": meta.doi_norm}).groupby("s").d:
        u = ds.unique()
        for d in u[1:]:
            a, b = find(u[0]), find(d)
            if a != b:
                parent[b] = a
    comp = meta.doi_norm.map(lambda d: find(d))
    print("recipe-linked groups:", comp.nunique(), "largest component DOIs:",
          meta.groupby(comp).doi_norm.nunique().max(), "records in multi-DOI components:",
          int(meta.groupby(comp).doi_norm.transform("nunique").gt(1).sum()), flush=True)
    pd.DataFrame({"Ref_ID": meta.Ref_ID, "recipe_group": comp}).to_csv(C.ROOT / "results/recipe_groups.csv", index=False)
    res = []
    gk = GroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    for k, (tr, te) in enumerate(gk.split(feat, groups=comp), 1):
        P = fit_all(tr, te, k, f"recipe_fold{k}", models=("Random Forest", "CatBoost"))
        res.append(frame(P, te, "Recipe-linked grouped", f"fold_{k}"))
        print("recipe fold", k, flush=True)
    pd.concat(res).to_csv(C.ROOT / "results/preds_recipe_grouped.csv.gz", index=False)
