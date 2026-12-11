"""Protocol C: interventional partial dependence for key categorical descriptors.

For held-out 2019-2021 records (one per DOI, fixed seed), the raw database fields are set to
each level, features are rebuilt with the original builder, transformed with the
training-fitted preprocessor, and passed to the chronological CatBoost and RF models
(original settings, full inverse-DOI weights). PD = DOI-balanced mean prediction.
HTL/ETL levels are evaluated within the architecture where they occur (n-i-p / p-i-n);
A-site families within Pb-only absorbers.
"""
import numpy as np, pandas as pd
from catboost import Pool
from sklearn.ensemble import RandomForestRegressor
import common as C
import psc_baseline_validation as base
import catboost_recency_analysis as CR

feat, num, tgt, meta, split, raw = C.load_all()
cfg = C.CONFIG
scheme, fold, off, tr, te = [p for p in C.partitions(split) if p[0] == "Chronological"][0]
xtr, xte, names, proc = C.encode(feat, num, tr, te, key=f"{scheme}_{fold}")
Y = tgt.to_numpy(float)
w = C.doi_weights(meta.doi_norm.iloc[tr].reset_index(drop=True), 1.0)
m, s = C.weighted_loc_scale(Y[tr], w)
ys = (Y[tr] - m) / s
cand = next(c for c in CR.CB_CANDIDATES if c["candidate"] == "depth6_lr0.10_l2-20")
cb = CR.catboost_model(cand, cfg.seed + 2019, 446); cb.fit(Pool(xtr, label=ys, weight=w))
rf = RandomForestRegressor(n_estimators=120, max_features=0.35, min_samples_leaf=2, max_samples=0.8,
                           bootstrap=True, random_state=cfg.seed + 2019, n_jobs=-1).fit(xtr, ys, sample_weight=w)
# sanity: identical to archived chronological predictions
assert np.allclose(cb.predict(xte) * s + m,
                   pd.read_csv(C.ROOT / "results/preds_cb_repro_chrono.csv.gz").pivot(index="Ref_ID", columns="target", values="y_pred")
                   .loc[meta.Ref_ID.iloc[te], C.TARGETS].to_numpy(), atol=1e-8)

rng = np.random.default_rng(cfg.seed)
test = raw.iloc[te].copy(); test["doi"] = meta.doi_norm.iloc[te].to_numpy()
reps = test.groupby("doi", sort=True).apply(lambda g: g.sample(1, random_state=int(rng.integers(1e9)))).reset_index(drop=True)
print("representatives", len(reps))

FAMILIES = {
    "MA": [("MA", 1.0)], "FA": [("FA", 1.0)], "Cs": [("Cs", 1.0)],
    "FA/MA": [("FA", 0.85), ("MA", 0.15)], "FA/Cs": [("Cs", 0.15), ("FA", 0.85)],
    "MA/Cs": [("Cs", 0.10), ("MA", 0.90)], "FA/MA/Cs": [("Cs", 0.05), ("FA", 0.79), ("MA", 0.16)],
}
SPECS = [
    ("HTL", "nip", "HTL_stack_sequence", ["Spiro-MeOTAD", "PTAA", "P3HT", "CuSCN", "none"]),
    ("HTL", "pin", "HTL_stack_sequence", ["PEDOT:PSS", "PTAA", "NiO-c", "NiO-np"]),
    ("ETL", "nip", "ETL_stack_sequence", ["TiO2-c | TiO2-mp", "TiO2-c", "SnO2-c", "SnO2-np", "ZnO-c"]),
    ("ETL", "pin", "ETL_stack_sequence", ["PCBM-60 | BCP", "PCBM-60", "C60 | BCP"]),
    ("A-site", "Pb-only", None, list(FAMILIES)),
]


def short_form(a, b, x):
    sp = lambda v: [i.strip() for i in str(v).split(";") if i.strip()]
    return "".join(sp(a)) + "".join(sp(b)) + "".join(sp(x))


def predict(frame):
    f, _ = base.build_features(frame[base.RAW_REQUIRED].reset_index(drop=True))
    x = C.sparse.csr_matrix(proc.transform(f)).astype(np.float32) if hasattr(C, "sparse") else proc.transform(f)
    return {"CatBoost": cb.predict(x) * s + m, "Random Forest": rf.predict(x) * s + m}


rows = []
for var, stratum, col, levels in SPECS:
    if var == "A-site":
        sub = reps[reps["Perovskite_composition_b_ions"].astype(str).str.strip().eq("Pb")].copy()
    else:
        sub = reps[reps["Cell_architecture"].astype(str).str.strip().eq(stratum)].copy()
    for lev in levels:
        mod = sub.copy()
        if var == "A-site":
            ions = "; ".join(i for i, _ in FAMILIES[lev]); co = "; ".join(f"{c:g}" for _, c in FAMILIES[lev])
            mod["Perovskite_composition_a_ions"] = ions
            mod["Perovskite_composition_a_ions_coefficients"] = co
            mod["Perovskite_composition_short_form"] = [short_form(ions, b, x) for b, x in
                                                         zip(mod["Perovskite_composition_b_ions"], mod["Perovskite_composition_c_ions"])]
        else:
            mod[col] = lev
        P = predict(mod)
        for mo, p in P.items():
            for j, t in enumerate(C.TARGETS):
                rows.append(pd.DataFrame({"variable": var, "stratum": stratum, "level": lev, "model": mo, "target": t,
                                          "doi": mod["doi"].to_numpy(), "pred": p[:, j]}))
        print(var, stratum, lev, len(mod), flush=True)
pdx = pd.concat(rows)
pdx.to_csv(C.ROOT / "results/categorical_pd_ice.csv.gz", index=False)

# observed support / DOI-balanced observed mean among held-out and training records
sup = []
for var, stratum, col, levels in SPECS:
    for part, idx in [("train<=2018", tr), ("test2019-21", te)]:
        r = raw.iloc[idx]; d = meta.doi_norm.iloc[idx]
        arch = r["Cell_architecture"].astype(str).str.strip()
        if var == "A-site":
            a = r["Perovskite_composition_a_ions"].astype(str).str.replace(" ", "")
            fam = a.map({"MA": "MA", "FA": "FA", "Cs": "Cs", "FA;MA": "FA/MA", "Cs;FA": "FA/Cs",
                         "Cs;MA": "MA/Cs", "Cs;FA;MA": "FA/MA/Cs"})
            mask_s = r["Perovskite_composition_b_ions"].astype(str).str.strip().eq("Pb")
            val = fam
        else:
            mask_s = arch.eq(stratum); val = r[col].astype(str).str.strip()
        for lev in levels:
            mk = (mask_s & val.eq(lev)).to_numpy()
            yy = tgt["PCE"].iloc[idx].to_numpy()[mk]; dd = d.to_numpy()[mk]
            ww = C.eval_weights(dd, "pub") if mk.sum() else np.array([])
            sup.append(dict(variable=var, stratum=stratum, level=lev, partition=part, records=int(mk.sum()),
                            DOI=int(len(set(dd))), observed_PCE_pubbal=float(np.average(yy, weights=ww)) if mk.sum() else np.nan))
pd.DataFrame(sup).to_csv(C.ROOT / "results/categorical_support.csv", index=False)

# summary with DOI-bootstrap CI (records are one per DOI, so resample rows)
summ = []
B = 1000
for (var, stratum, mo, t), g in pdx.groupby(["variable", "stratum", "model", "target"], sort=False):
    wide = g.pivot(index="doi", columns="level", values="pred")
    levels = [l for spec in SPECS if spec[0] == var and spec[1] == stratum for l in spec[3]]
    wide = wide[levels]; ref = levels[0]
    idx = np.random.default_rng(cfg.seed + 7).integers(0, len(wide), (B, len(wide)))
    arr = wide.to_numpy()
    for k, lev in enumerate(levels):
        diff = arr[:, k] - arr[:, 0]
        bs = diff[idx].mean(1); bl = arr[:, k][idx].mean(1)
        summ.append(dict(variable=var, stratum=stratum, model=mo, target=t, level=lev, reference=ref, n_DOI=len(wide),
                         PD=arr[:, k].mean(), PD_lo=np.percentile(bl, 2.5), PD_hi=np.percentile(bl, 97.5),
                         diff_vs_ref=diff.mean(), diff_lo=np.percentile(bs, 2.5), diff_hi=np.percentile(bs, 97.5)))
S = pd.DataFrame(summ)
S.to_csv(C.ROOT / "results/categorical_pd_summary.csv", index=False)
print(S[S.target.eq("PCE")].round(3).to_string())
