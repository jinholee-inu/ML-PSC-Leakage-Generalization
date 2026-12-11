"""Step 1b: re-run original CatBoost model selection + final fits; compare with archive."""
import sys, time
import numpy as np, pandas as pd
import common as C
import catboost_recency_analysis as CR

feat, num, tgt, meta, split, raw = C.load_all()
cfg = C.CONFIG
arch = pd.read_csv(C.ARCH / "catboost_recency/catboost_recency_predictions.csv.gz")
arch = arch[arch.condition.eq("CatBoost | Full DOI")]
which = sys.argv[1:] or ["chrono"]
rows = []
for scheme, fold, off, tr, te in C.partitions(split, which=tuple(which)):
    t0 = time.time()
    sel = []
    cand, iters = CR.select_catboost_config(f"{scheme}_{fold}", feat, tgt, meta, tr, num, cfg,
                                            [dict(c) for c in CR.CB_CANDIDATES], 2, sel)
    pred, diag = CR.fit_catboost_partition(feat, tgt, meta, tr, te, num, cfg, cand, iters, 0.0, off)
    pd.DataFrame(sel).to_csv(C.ROOT / f"results/cb_repro_selection_{scheme}_{fold}.csv", index=False)
    for j, t in enumerate(C.TARGETS):
        rows.append(pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(),
                                  "scheme": scheme, "fold": fold, "target": t,
                                  "y_true": tgt.iloc[te, j].to_numpy(), "y_pred": pred[:, j]}))
    print(scheme, fold, cand["candidate"], iters, f"{time.time()-t0:.0f}s", flush=True)
out = pd.concat(rows)
out.to_csv(C.ROOT / f"results/preds_cb_repro_{'_'.join(which)}.csv.gz", index=False)
m = out.merge(arch[["Ref_ID", "target", "scheme", "y_pred"]].replace(
    {"scheme": {"Chronological >2018": "Chronological", "DOI-grouped 5-fold": "DOI-grouped"}}),
    on=["Ref_ID", "target", "scheme"], suffixes=("", "_arch"))
print("matched", len(m), "of", len(out), "max|diff|", np.abs(m.y_pred - m.y_pred_arch).max())
