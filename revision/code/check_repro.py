import numpy as np, pandas as pd
import common as C
p = pd.read_csv(C.ROOT / "results/preds_baseline.csv.gz")
rows = []
for (s, w, mo, t), g in p.groupby(["scheme", "weighting", "model", "target"]):
    d = C.metrics(g.y_true, g.y_pred)
    pb = C.metrics(g.y_true, g.y_pred, C.eval_weights(g.doi_norm, "pub"))
    hi = g[g.y_true >= 20]
    rows.append(dict(scheme=s, weighting=w, model=mo, target=t, n=len(g), R2=d["R2"], MAE=d["MAE"],
                     R2_pub=pb["R2"], MAE_pub=pb["MAE"], hiN=len(hi),
                     hi_bias=(hi.y_pred - hi.y_true).mean() if len(hi) else np.nan))
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r[r.target.eq("PCE")].round(4).to_string())
# inflation row-wise vs grouped, unweighted
u = r[r.weighting.eq("Unweighted")].set_index(["scheme", "model", "target"])
for mo in ["Elastic Net", "Random Forest"]:
    print(mo, [round(u.loc[("Row-wise", mo, t), "R2"] - u.loc[("DOI-grouped", mo, t), "R2"], 3) for t in C.TARGETS])
r.to_csv(C.ROOT / "results/repro_baseline_metrics.csv", index=False)
