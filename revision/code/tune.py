"""Nested, equal-budget hyperparameter search for each model family (protocol section A).

usage: python tune.py FAMILY PARTITION [N_CONFIGS]
  FAMILY in {CatBoost, Random Forest, XGBoost, LightGBM, MLP}
  PARTITION in {chrono, g1..g5}
Selection uses only the outer training partition (2 inner DOI-grouped folds).
"""
import sys, time, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
import common as C
from models import Model, sample_space, ORIGINAL

family, part = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
import os
OUT = C.ROOT / os.environ.get("TUNE_OUT", "results/tuning"); OUT.mkdir(parents=True, exist_ok=True)
tag = f"{family.replace(' ', '')}_{part}"
if (OUT / f"pred_{tag}.csv.gz").exists():
    print("done already", tag); sys.exit()

feat, num, tgt, meta, split, raw = C.load_all()
parts = {("chrono" if s == "Chronological" else f"g{o}"): (s, f, o, tr, te)
         for s, f, o, tr, te in C.partitions(split)}
scheme, fold, off, tr, te = parts[part]

configs = sample_space(family, N)
if family in ORIGINAL:
    configs = [ORIGINAL[family]] + configs
if family == "CatBoost":  # the three original candidates are also evaluated
    import catboost_recency_analysis as CR
    for c in CR.CB_CANDIDATES:
        configs.insert(0, dict(depth=c["depth"], learning_rate=c["learning_rate"], l2_leaf_reg=c["l2_leaf_reg"],
                               rsm=0.5, subsample=0.8, iterations=c["iterations"], config_id="CBorig_" + c["candidate"]))

Y = tgt.to_numpy(float)
groups = meta["doi_norm"].iloc[tr].to_numpy()
inner = list(GroupKFold(n_splits=2).split(tr, groups=groups))
rows = []
cache = {}
for k, (a, b) in enumerate(inner, 1):
    itr, iva = tr[a], tr[b]
    xtr, xva, _, _ = C.encode(feat, num, itr, iva, key=f"inner_{part}_{k}")
    w = C.doi_weights(meta["doi_norm"].iloc[itr].reset_index(drop=True), 1.0)
    m, s = C.weighted_loc_scale(Y[itr], w)
    wva = C.eval_weights(meta["doi_norm"].iloc[iva], "pub")
    cache[k] = (xtr, xva, w, m, s, wva, iva)
for ci, cfg in enumerate(configs):
    for k in (1, 2):
        xtr, xva, w, m, s, wva, iva = cache[k]
        itr = tr[inner[k - 1][0]]
        t0 = time.time()
        mod = Model(family, cfg, C.SEED + k * 100 + ci)
        best = mod.fit(xtr, (Y[itr] - m) / s, w, xva, (Y[iva] - m) / s, wva)
        p = mod.predict(xva) * s + m
        score = float(np.mean([np.average(np.abs(p[:, j] - Y[iva, j]), weights=wva) / s[j] for j in range(4)]))
        rows.append(dict(family=family, partition=part, config_id=cfg["config_id"],
                         config=json.dumps({kk: vv for kk, vv in cfg.items() if kk != "config_id"}),
                         inner_fold=k, score=score, best_iter=json.dumps(best), seconds=time.time() - t0))
        print(tag, cfg["config_id"], k, f"{score:.5f}", best, f"{time.time()-t0:.0f}s", flush=True)
sel = pd.DataFrame(rows)
sel["mean_score"] = sel.groupby("config_id")["score"].transform("mean")
best_id = sel.groupby("config_id")["score"].mean().idxmin()
cfg = next(c for c in configs if c["config_id"] == best_id)
bi = [json.loads(v) for v in sel.loc[sel.config_id.eq(best_id), "best_iter"]]
n_iter = None
if family in ("CatBoost", "MLP"):
    n_iter = int(np.median(bi)); n_iter = max(10, n_iter)
elif family in ("XGBoost", "LightGBM"):
    n_iter = [max(10, int(np.median([b[j] for b in bi]))) for j in range(4)]
sel["selected"] = sel.config_id.eq(best_id)
sel["final_iterations"] = json.dumps(n_iter)
sel.to_csv(OUT / f"selection_{tag}.csv", index=False)

xtr, xte, _, _ = C.encode(feat, num, tr, te, key=f"{scheme}_{fold}")
w = C.doi_weights(meta["doi_norm"].iloc[tr].reset_index(drop=True), 1.0)
m, s = C.weighted_loc_scale(Y[tr], w)
t0 = time.time()
mod = Model(family, cfg, C.SEED + off)
mod.fit(xtr, (Y[tr] - m) / s, w, n_iter=n_iter)
P = mod.predict(xte) * s + m
out = []
for j, t in enumerate(C.TARGETS):
    out.append(pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(),
                             "publication_year": meta.publication_year.iloc[te].to_numpy(),
                             "scheme": scheme, "fold": fold, "model": family + " (tuned)", "config_id": best_id,
                             "target": t, "y_true": Y[te, j], "y_pred": P[:, j]}))
pd.concat(out).to_csv(OUT / f"pred_{tag}.csv.gz", index=False)
print("FINAL", tag, best_id, n_iter, f"{time.time()-t0:.0f}s", flush=True)
