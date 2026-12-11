"""Protocol D (sensitivity), DOI-grouped folds: standard split-CQR vs archived refit procedure.

Archived: correction from an inner MultiQuantile model (fit on the three remaining folds, calibrated on
the next frozen fold) added to a quantile model refitted on all four training folds.
Standard split CQR: the inner model itself, plus the same correction, is applied to the outer test fold.
"""
import re
import numpy as np, pandas as pd
from catboost import CatBoostRegressor, Pool
import common as C

ALPHAS = [0.025, 0.05, 0.95, 0.975]
feat, num, tgt, meta, split, raw = C.load_all()
y = tgt.PCE.to_numpy(float)
arch = pd.read_csv(C.ARCH / "catboost_uncertainty/catboost_uncertainty_ood_predictions.csv.gz")
diag = pd.read_csv(C.ARCH / "catboost_uncertainty/catboost_uncertainty_calibration_diagnostics.csv")

def wq(v, q, w):
    o = np.argsort(v, kind="mergesort"); v = v[o]; w = w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))

def pubw(d):
    d = pd.Series(np.asarray(d)); return d.map(d.value_counts()).to_numpy(float) ** -1.0

folds = sorted(int(v) for v in split.grouped_fold.unique())
outs = []
for k in folds:
    sel = pd.read_csv(C.ROOT / f"results/cb_repro_selection_DOI-grouped_fold_{k}.csv")
    cand = sel.selected_candidate.iloc[0]; iters = int(sel.selected_final_iterations.iloc[0])
    d, lr, l2 = re.match(r"depth(\d+)_lr([\d.]+)_l2-(\d+)", cand).groups()
    calf = folds[k % 5]
    fit = np.flatnonzero(~split.grouped_fold.isin([k, calf]).to_numpy())
    cal = np.flatnonzero(split.grouped_fold.eq(calf).to_numpy())
    te = np.flatnonzero(split.grouped_fold.eq(k).to_numpy())
    xfit, xother, _, _ = C.encode(feat, num, fit, np.concatenate([cal, te]), key=f"cqr_fit_g{k}")
    w = C.doi_weights(meta.doi_norm.iloc[fit].reset_index(drop=True), 1.0)
    mu = np.average(y[fit], weights=w); sd = np.sqrt(np.average((y[fit] - mu) ** 2, weights=w))
    mdl = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(str(a) for a in ALPHAS), iterations=iters,
                            depth=int(d), learning_rate=float(lr), l2_leaf_reg=float(l2), bootstrap_type="Bernoulli",
                            subsample=0.80, rsm=0.50, random_strength=1.0, random_seed=C.SEED + k + 30000,
                            thread_count=-1, allow_writing_files=False, verbose=False)
    mdl.fit(Pool(xfit, label=(y[fit] - mu) / sd, weight=w))
    q = np.sort(np.asarray(mdl.predict(xother)).reshape(-1, 4) * sd + mu, axis=1)
    qc, qt = q[:len(cal)], q[len(cal):]
    pw = pubw(meta.doi_norm.iloc[cal]); corr = {}
    for nom, lo, hi in [(90, 1, 2), (95, 0, 3)]:
        s = np.maximum(qc[:, lo] - y[cal], y[cal] - qc[:, hi]); corr[nom] = max(0.0, wq(s, nom / 100, pw))
        ref = diag[(diag.scheme.str.startswith("DOI")) & (diag.outer_fold == f"fold_{k}") & np.isclose(diag.nominal_coverage, nom / 100)]
        print(f"fold {k} cal fold {calf} {cand} it={iters} corr{nom}={corr[nom]:.6f} archived={ref.conformal_correction.iloc[0]:.6f}")
    o = pd.DataFrame({"fold": k, "Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(), "y_true": y[te]})
    for nom, lo, hi in [(90, 1, 2), (95, 0, 3)]:
        o[f"split_lower_{nom}"] = qt[:, lo] - corr[nom]; o[f"split_upper_{nom}"] = qt[:, hi] + corr[nom]
        o[f"split_cov_{nom}"] = (y[te] >= o[f"split_lower_{nom}"]) & (y[te] <= o[f"split_upper_{nom}"])
    outs.append(o)
out = pd.concat(outs, ignore_index=True)
out.to_csv(C.ROOT / "results/cb_split_cqr_grouped.csv.gz", index=False)
a = arch[arch.scheme.str.startswith("DOI")].set_index("Ref_ID").loc[out.Ref_ID]
ew = C.eval_weights(out.doi_norm, "pub")
for nom in (90, 95):
    wd = out[f"split_upper_{nom}"] - out[f"split_lower_{nom}"]
    print(nom, "grouped split-CQR pub cov", round(np.average(out[f"split_cov_{nom}"], weights=ew), 4), "width", round(np.average(wd, weights=ew), 3),
          "| archived cov", round(np.average(a[f"interval_{nom}_covered"].to_numpy(), weights=ew), 4))
