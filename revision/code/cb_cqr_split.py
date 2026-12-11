"""Protocol D (sensitivity): standard split-CQR for chronological CatBoost PCE intervals.

Archived procedure: correction estimated with a quantile model fitted <=2017 and calibrated on
2018, then added to a quantile model refitted on <=2018. Standard split CQR applies the
<=2017 model itself (plus its 2018 correction) to 2019-2021. Both are reported.
Also stores 2018 calibration half-widths for the CatBoost warning-policy floor.
"""
import numpy as np, pandas as pd
from catboost import CatBoostRegressor, Pool
import common as C

ALPHAS = [0.025, 0.05, 0.95, 0.975]
feat, num, tgt, meta, split, raw = C.load_all()
seed = C.SEED + 2019
fit = np.flatnonzero(split.publication_year.le(2017).to_numpy())
cal = np.flatnonzero(split.publication_year.eq(2018).to_numpy())
te = np.flatnonzero(split.chronological_role.eq("test_2019_onward").to_numpy())


def wq(v, q, w):
    o = np.argsort(v, kind="mergesort"); v = v[o]; w = w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def pubw(d):
    d = pd.Series(np.asarray(d)); return d.map(d.value_counts()).to_numpy(float) ** -1.0


xfit, xother, _, _ = C.encode(feat, num, fit, np.concatenate([cal, te]), key="cqr_fit_le2017")
y = tgt.PCE.to_numpy(float)
w = C.doi_weights(meta.doi_norm.iloc[fit].reset_index(drop=True), 1.0)
mu = np.average(y[fit], weights=w); sd = np.sqrt(np.average((y[fit] - mu) ** 2, weights=w))
mdl = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(str(a) for a in ALPHAS), iterations=446,
                        depth=6, learning_rate=0.10, l2_leaf_reg=20.0, bootstrap_type="Bernoulli", subsample=0.80,
                        rsm=0.50, random_strength=1.0, random_seed=seed + 30000, thread_count=-1,
                        allow_writing_files=False, verbose=False)
mdl.fit(Pool(xfit, label=(y[fit] - mu) / sd, weight=w))
q = np.sort(np.asarray(mdl.predict(xother)).reshape(-1, 4) * sd + mu, axis=1)
qc, qt = q[:len(cal)], q[len(cal):]
pw = pubw(meta.doi_norm.iloc[cal])
corr = {}
for nom, lo, hi in [(90, 1, 2), (95, 0, 3)]:
    s = np.maximum(qc[:, lo] - y[cal], y[cal] - qc[:, hi])
    corr[nom] = max(0.0, wq(s, nom / 100, pw))
print("corrections (archived 90: 1.373401, 95: 1.582954):", corr)
arch = pd.read_csv(C.ARCH / "catboost_uncertainty/catboost_uncertainty_ood_predictions.csv.gz")
arch = arch[arch.scheme.str.startswith("Chrono")].set_index("Ref_ID").loc[meta.Ref_ID.iloc[te]]
out = pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[te].to_numpy(), "doi_norm": meta.doi_norm.iloc[te].to_numpy(),
                    "y_true": y[te], "y_pred_point": arch.y_pred.to_numpy()})
for nom, lo, hi in [(90, 1, 2), (95, 0, 3)]:
    out[f"split_lower_{nom}"] = qt[:, lo] - corr[nom]; out[f"split_upper_{nom}"] = qt[:, hi] + corr[nom]
    out[f"split_cov_{nom}"] = (y[te] >= out[f"split_lower_{nom}"]) & (y[te] <= out[f"split_upper_{nom}"])
out.to_csv(C.ROOT / "results/cb_split_cqr_chrono.csv.gz", index=False)
calhw = pd.DataFrame({"Ref_ID": meta.Ref_ID.iloc[cal].to_numpy(), "doi_norm": meta.doi_norm.iloc[cal].to_numpy(),
                      "half_width_95": 0.5 * ((qc[:, 3] + corr[95]) - (qc[:, 0] - corr[95]))})
calhw.to_csv(C.ROOT / "results/cb_calibration2018_halfwidth.csv", index=False)
ew = C.eval_weights(out.doi_norm, "pub")
for nom in (90, 95):
    width = out[f"split_upper_{nom}"] - out[f"split_lower_{nom}"]
    print(nom, "split-CQR pub coverage", round(np.average(out[f"split_cov_{nom}"], weights=ew), 4),
          "pub mean width", round(np.average(width, weights=ew), 3),
          "| archived coverage", round(np.average(arch[f"interval_{nom}_covered"], weights=ew), 4))
hi = out.y_true >= 20
print("high-PCE split cov95", round(np.average(out.split_cov_95[hi], weights=C.eval_weights(out.doi_norm[hi], "pub")), 4))
print("CatBoost 2018 floor (5th pub-weighted pct of 95% half-width):",
      wq(calhw.half_width_95.to_numpy(), 0.05, pubw(calhw.doi_norm)))
