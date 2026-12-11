"""Protocol E (CatBoost variant): same locked rule applied with CatBoost's own model-specific
quantities (leaf-support OOD, feature OOD from the CatBoost run, interval multiplier relative to
a floor = 5th publication-weighted percentile of 2018 calibration half-widths). Model-agnostic
triggers (domain support, composition-cell support, formula novelty) unchanged. PCE only."""
import numpy as np, pandas as pd
import common as C

R = C.ROOT
REL = C.ARCH
a = pd.read_csv(REL / "mixed_pb_sn_warning/mixed_pb_sn_warning_assignments.csv.gz")
a = a[a.target.eq("PCE")]
cb = pd.read_csv(C.ARCH / "catboost_uncertainty/catboost_uncertainty_ood_predictions.csv.gz")
cb = cb[cb.scheme.str.startswith("Chrono")].set_index("Ref_ID").loc[a.Ref_ID]
cal = pd.read_csv(R / "results/cb_calibration2018_halfwidth.csv")


def wq(v, q, w):
    o = np.argsort(v, kind="mergesort"); v = np.asarray(v)[o]; w = np.asarray(w)[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum(); return float(np.interp(q, c, v))


pw = 1 / cal.doi_norm.map(cal.doi_norm.value_counts())
floor = wq(cal.half_width_95.to_numpy(), 0.05, pw.to_numpy())
f = pd.DataFrame({"Ref_ID": a.Ref_ID.to_numpy(), "doi_norm": a.doi_norm.to_numpy(), "y_true": a.y_true.to_numpy(),
                  "y_pred": cb.y_pred.to_numpy(), "formula_unseen": a.formula_unseen_historical.astype(bool).to_numpy(),
                  "cell": a.composition_cell_historical_DOI.to_numpy(),
                  "feat_ood": cb.feature_ood_percentile.to_numpy(), "model_ood": cb.model_ood_percentile.to_numpy(),
                  "mult": (cb.interval_95_half_width / floor).to_numpy(), "cov95": cb.interval_95_covered.to_numpy(),
                  "rf_tier": a.warning_tier.to_numpy()})
f["abs_err"] = (f.y_pred - f.y_true).abs()
crit = f.formula_unseen | (f.cell < 5) | (f.feat_ood >= .95) | (f.model_ood >= .95) | (f.mult >= 2.5)
f["cb_tier"] = np.where(crit, "Red", "Amber")  # 57 < 100 historical DOI -> no Green
f.to_csv(R / "results/cb_policy_assignments.csv", index=False)
pm = lambda g: g.groupby("doi_norm").abs_err.mean().mean()
print("CatBoost floor half-width:", round(floor, 3), "multiplier range", f.mult.min().round(2), f.mult.max().round(2))
for t in ["Amber", "Red"]:
    g = f[f.cb_tier.eq(t)]
    print(t, len(g), g.doi_norm.nunique(), "pubMAE", round(pm(g), 3) if len(g) else None)
print("ratio", round(pm(f[f.cb_tier.eq('Red')]) / pm(f[f.cb_tier.eq('Amber')]), 3))
print(pd.crosstab(f.rf_tier, f.cb_tier))
print("triggers:", dict(formula=int(f.formula_unseen.sum()), cell=int((f.cell < 5).sum()), feat=int((f.feat_ood >= .95).sum()),
                        model=int((f.model_ood >= .95).sum()), mult=int((f.mult >= 2.5).sum())))
