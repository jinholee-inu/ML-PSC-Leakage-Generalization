"""Protocol B.1/B.2: high-PCE underprediction on identical future records.

Compares chronological predictions (training <=2018) with DOI-grouped CV predictions
(training includes other 2019-2021 publications) for the same 2019-2021 records, and contrasts
bias conditional on measured PCE with bias conditional on predicted PCE.
"""
import numpy as np, pandas as pd
import common as C

R = C.ROOT
split = pd.read_csv(C.DATA / "split_manifest.csv")
fut = set(split.Ref_ID[split.chronological_role.eq("test_2019_onward")])
bl = pd.read_csv(R / "results/preds_baseline.csv.gz")
bl = bl[bl.target.eq("PCE") & bl.scheme.isin(["DOI-grouped", "Chronological"])]
bl["label"] = bl.model + " | " + bl.weighting
cb = pd.read_csv(C.ARCH / "catboost_recency/catboost_recency_predictions.csv.gz")
cb = cb[cb.condition.eq("CatBoost | Full DOI") & cb.target.eq("PCE")].copy()
cb["scheme"] = cb.scheme.map({"DOI-grouped 5-fold": "DOI-grouped", "Chronological >2018": "Chronological"})
cb["label"] = "CatBoost | Full"
extra = []
tun = R / "results/tuning"
for f in sorted(tun.glob("pred_*.csv.gz")):
    t = pd.read_csv(f); t = t[t.target.eq("PCE")]
    t["scheme"] = t.scheme.map({"DOI-grouped": "DOI-grouped", "Chronological": "Chronological"}); t["label"] = t.model
    extra.append(t)
cols = ["Ref_ID", "doi_norm", "scheme", "label", "y_true", "y_pred"]
P = pd.concat([bl[cols], cb[cols]] + [e[cols] for e in extra], ignore_index=True)
P = P[P.Ref_ID.isin(fut)]
labels = [l for l in P.label.unique() if set(P[P.label.eq(l)].scheme) == {"DOI-grouped", "Chronological"}
          and P[P.label.eq(l) & P.scheme.eq("DOI-grouped")].Ref_ID.nunique() == 9116]
rows = []
B = 1000
for lab in labels:
    w = P[P.label.eq(lab)].pivot_table(index=["Ref_ID", "doi_norm", "y_true"], columns="scheme", values="y_pred").reset_index()
    hi = w[w.y_true >= 20].copy()
    hi["d_ch"] = hi.Chronological - hi.y_true; hi["d_gr"] = hi["DOI-grouped"] - hi.y_true
    g = hi.groupby("doi_norm")[["d_ch", "d_gr"]].agg(["sum", "count"])
    s = np.column_stack([g[("d_ch", "sum")], g[("d_gr", "sum")], g[("d_ch", "count")]])
    rng = np.random.default_rng(C.SEED)
    bs = []
    for _ in range(B):
        t = s[rng.integers(0, len(s), len(s))].sum(0)
        bs.append(((t[0] - t[1]) / t[2]))
    rows.append(dict(model=lab, records=len(hi), DOI=hi.doi_norm.nunique(),
                     bias_chronological=hi.d_ch.mean(), bias_DOI_grouped=hi.d_gr.mean(),
                     temporal_component=hi.d_ch.mean() - hi.d_gr.mean(),
                     temporal_lo=np.percentile(bs, 2.5), temporal_hi=np.percentile(bs, 97.5),
                     max_pred_chrono=w.Chronological.max(), max_pred_grouped=w["DOI-grouped"].max(),
                     frac_pred_ge20_chrono=(w.Chronological >= 20).mean(),
                     # conditional on prediction: mean residual (y - yhat) among predicted >= 18
                     calib_gap_pred_ge18_chrono=(w.y_true - w.Chronological)[w.Chronological >= 18].mean(),
                     n_pred_ge18_chrono=int((w.Chronological >= 18).sum())))
D = pd.DataFrame(rows)
D.to_csv(R / "results/highpce_decomposition.csv", index=False)
pd.set_option("display.width", 250)
print(D.round(3).to_string())
