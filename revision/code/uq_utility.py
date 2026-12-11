"""Protocol D: conditional calibration, selective prediction and screening utility (chronological PCE).

Uses archived interval predictions (CatBoost CQR and RF) without refitting. Subgroups are
defined only from information available at prediction time (predicted PCE, composition domain,
historical support, formula novelty) except for the measured-PCE rows, which are retrospective.
"""
import numpy as np, pandas as pd
import common as C

R = C.ROOT
REL = C.ARCH / "composition_domain"
cb = pd.read_csv(C.ARCH / "catboost_uncertainty/catboost_uncertainty_ood_predictions.csv.gz")
rf = pd.read_csv(C.ARCH / "uncertainty_rf/uncertainty_ood_predictions.csv.gz")
cb = cb[cb.scheme.str.startswith("Chrono")].assign(model="CatBoost")
rf = rf[rf.scheme.str.startswith("Chrono") & rf.target.eq("PCE")].assign(model="Random Forest")
asg = pd.read_csv(REL / "composition_domain_assignments.csv.gz")
sup = pd.read_csv(REL / "composition_domain_support.csv")
print(sup.columns.tolist())
cols = ["Ref_ID", "a_site_pattern", "b_site_pattern", "composition_domain", "formula_unseen_historical"]
B = 1000


def boot_mean(df, col, seed):
    """Publication-balanced mean and DOI-cluster bootstrap CI (equal total weight per DOI)."""
    if len(df) == 0:
        return np.nan, np.nan, np.nan
    g = df.groupby("doi_norm")[col].mean().to_numpy()  # equal weight per DOI
    rng = np.random.default_rng(seed)
    bs = g[rng.integers(0, len(g), (B, len(g)))].mean(1)
    return g.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


frames = []
for d in (cb, rf):
    d = d.merge(asg[cols], on="Ref_ID", how="left", validate="one_to_one")
    d["abs_err"] = (d.y_pred - d.y_true).abs()
    d["cov95"] = d.interval_95_covered.astype(float); d["cov90"] = d.interval_90_covered.astype(float)
    d["width95"] = 2 * d.interval_95_half_width
    frames.append(d)
D = pd.concat(frames, ignore_index=True)
assert D.groupby("model").size().eq(9116).all() and D.a_site_pattern.notna().all()

# historical DOI support of each composition domain (train <= 2018)
split = pd.read_csv(C.DATA / "split_manifest.csv")
hist = asg.merge(split[["Ref_ID", "chronological_role"]], on="Ref_ID")
hist = hist[hist.chronological_role.eq("train_through_2018")]
dom_sup = hist.groupby("composition_domain").doi_norm.nunique()
D["domain_hist_DOI"] = D.composition_domain.map(dom_sup).fillna(0)
D["support_bin"] = pd.cut(D.domain_hist_DOI, [-1, 19, 99, np.inf], labels=["<20 DOI", "20-99 DOI", ">=100 DOI"]).astype(str)
D["pred_bin"] = pd.cut(D.y_pred, [-np.inf, 10, 15, 18, np.inf], labels=["<10", "10-15", "15-18", ">=18"], right=False).astype(str)
D["meas_bin"] = pd.cut(D.y_true, [-np.inf, 10, 15, 20, np.inf], labels=["<10", "10-15", "15-20", ">=20"], right=False).astype(str)
D["B_site"] = D.b_site_pattern
D["formula"] = np.where(D.formula_unseen_historical, "unseen formula", "seen formula")

rows = []
groupings = [("All", None), ("Predicted PCE (%)", "pred_bin"), ("Measured PCE (%) [retrospective]", "meas_bin"),
             ("B-site domain", "B_site"), ("A-site domain", "a_site_pattern"), ("Domain historical support", "support_bin"),
             ("Formula novelty", "formula")]
for mo, d in D.groupby("model"):
    for gname, col in groupings:
        parts = [("all", d)] if col is None else list(d.groupby(col))
        for lev, g in parts:
            r = dict(model=mo, grouping=gname, level=lev, records=len(g), DOI=g.doi_norm.nunique())
            for k, c in enumerate(["cov95", "cov90", "width95", "abs_err"]):
                v, lo, hi = boot_mean(g, c, C.SEED + k)
                r.update({c: v, c + "_lo": lo, c + "_hi": hi})
            g2 = g.assign(r=g.y_pred - g.y_true)
            r["bias"] = boot_mean(g2, "r", C.SEED)[0]
            rows.append(r)
cond = pd.DataFrame(rows)
cond.to_csv(R / "results/uq_conditional_calibration.csv", index=False)
pd.set_option("display.width", 250)
print(cond[cond.records >= 1].round(3).to_string())

# selective prediction within subgroups (retain lowest-width fraction; random-retention MAE = full MAE)
sel = []
subsets = {"All": lambda d: d, "Predicted PCE >=15%": lambda d: d[d.y_pred >= 15],
           "Domain support <100 DOI": lambda d: d[d.domain_hist_DOI < 100],
           "Mixed Pb-Sn": lambda d: d[d.B_site.str.startswith("Pb+Sn")],
           "Measured PCE >=20% [retrospective]": lambda d: d[d.y_true >= 20]}
for mo, d in D.groupby("model"):
    for sname, f in subsets.items():
        g = f(d)
        if len(g) == 0:
            continue
        for keep in [1.0, 0.75, 0.5, 0.25]:
            thr = np.quantile(g.width95, keep) if keep < 1 else np.inf
            k = g[g.width95 <= thr]
            v, lo, hi = boot_mean(k, "abs_err", C.SEED + 11)
            sel.append(dict(model=mo, subset=sname, retained=keep, records=len(k), DOI=k.doi_norm.nunique(),
                            MAE_pub=v, lo=lo, hi=hi))
S = pd.DataFrame(sel)
S["MAE_change_vs_full_%"] = 100 * (S.MAE_pub / S.groupby(["model", "subset"]).MAE_pub.transform("first") - 1)
S.to_csv(R / "results/uq_selective_subgroups.csv", index=False)
print(S.round(3).to_string())

# screening utility: identify measured >=20% devices (retrospective)
scr = []
for mo, d in D.groupby("model"):
    pos = d.y_true >= 20
    rules = {"point >= 20": d.y_pred >= 20, "point >= 18": d.y_pred >= 18, "point >= 17": d.y_pred >= 17,
             "upper90 >= 20": d.interval_90_upper >= 20, "upper95 >= 20": d.interval_95_upper >= 20}
    for rn, flag in rules.items():
        tp = (flag & pos).sum()
        scr.append(dict(model=mo, rule=rn, flagged=int(flag.sum()), flagged_frac=flag.mean(), true_pos=int(tp),
                        recall=tp / pos.sum(), precision=tp / max(flag.sum(), 1), base_rate=pos.mean()))
    # ranking: precision among top-k by point vs by upper bound
    for k in [100, 250, 500]:
        for key in ["y_pred", "interval_90_upper"]:
            top = d.nlargest(k, key)
            scr.append(dict(model=mo, rule=f"top{k} by {key}", flagged=k, precision=(top.y_true >= 20).mean(),
                            recall=(top.y_true >= 20).sum() / pos.sum(), base_rate=pos.mean()))
SC = pd.DataFrame(scr); SC.to_csv(R / "results/uq_screening.csv", index=False)
print(SC.round(3).to_string())

# error discrimination: AUROC of width for |error| > 5 pp, publication-balanced
from sklearn.metrics import roc_auc_score
for mo, d in D.groupby("model"):
    w = C.eval_weights(d.doi_norm, "pub")
    for thr in [5.0]:
        lab = (d.abs_err > thr).astype(int)
        print(mo, "AUROC width->|err|>5:", round(roc_auc_score(lab, d.width95, sample_weight=w), 3),
              "feature OOD:", round(roc_auc_score(lab, d.feature_ood_percentile, sample_weight=w), 3),
              "model OOD:", round(roc_auc_score(lab, d.model_ood_percentile, sample_weight=w), 3), "pos rate", round(lab.mean(), 3))
