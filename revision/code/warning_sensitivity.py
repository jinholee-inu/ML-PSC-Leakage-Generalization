"""Protocol E: sensitivity of the locked mixed Pb-Sn warning policy (RF) and a CatBoost variant.

Uses the archived locked assignments (all flags were computed from <=2018 information).
Thresholds varied one at a time around the locked policy and jointly (full grid).
"""
import itertools
import numpy as np, pandas as pd
import common as C

R = C.ROOT
REL = C.ARCH
a = pd.read_csv(REL / "mixed_pb_sn_warning/mixed_pb_sn_warning_assignments.csv.gz")
print(a.shape, a.warning_tier.value_counts().to_dict())
print(a.groupby("target").warning_tier.value_counts().unstack())
HIST_DOI = int(a.mixed_domain_historical_DOI.iloc[0])
B = 1000


def tiers(f, green_doi, ood_c, ood_m, mult_c, mult_m, cell_c, cell_s, model_ood=True):
    crit = (f.formula_unseen_historical.astype(bool) | f.feature_ood_percentile.ge(ood_c)
            | f.composition_cell_historical_DOI.lt(cell_c) | f.uncertainty_multiplier.ge(mult_c))
    if model_ood:
        crit |= f.model_ood_percentile.ge(ood_c)
    mod = (f.feature_ood_percentile.ge(ood_m) | f.composition_cell_historical_DOI.lt(cell_s)
           | f.uncertainty_multiplier.ge(mult_m))
    if model_ood:
        mod |= f.model_ood_percentile.ge(ood_m)
    if HIST_DOI < 10:
        return pd.Series("Red", index=f.index)
    if HIST_DOI >= green_doi:
        return pd.Series(np.where(crit, "Red", np.where(mod, "Amber", "Green")), index=f.index)
    return pd.Series(np.where(crit, "Red", "Amber"), index=f.index)


def pub_mae(g):
    if len(g) == 0:
        return np.nan
    return g.groupby("doi_norm").absolute_error.mean().mean()


def ratio_ci(f, t, seed):
    """DOI-cluster bootstrap of Red/Amber publication-balanced MAE ratio."""
    d = f.assign(t=t.to_numpy())
    per = d.groupby(["doi_norm", "t"]).absolute_error.mean().unstack()
    reds, ambs = per.get("Red"), per.get("Amber")
    if reds is None or ambs is None or reds.notna().sum() < 2 or ambs.notna().sum() < 2:
        return np.nan, np.nan, np.nan
    rv, av = reds.to_numpy(), ambs.to_numpy()
    rng = np.random.default_rng(seed); n = len(per)
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        r, am = np.nanmean(rv[i]), np.nanmean(av[i])
        bs.append(r / am)
    return np.nanmean(rv) / np.nanmean(av), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


locked = dict(green_doi=100, ood_c=0.95, ood_m=0.90, mult_c=2.5, mult_m=1.5, cell_c=5, cell_s=10)
# check reproduction of locked tiers
chk = tiers(a, **locked)
assert (chk.to_numpy() == a.warning_tier.to_numpy()).all(), "locked policy not reproduced"

one_at_a_time = [("locked", {})]
one_at_a_time += [(f"Green DOI >= {g}", {"green_doi": g}) for g in [25, 50, 57, 75, 150]]
one_at_a_time += [(f"OOD Red >= P{int(o*100)}", {"ood_c": o}) for o in [0.90, 0.99]]
one_at_a_time += [(f"Interval Red >= {m}x", {"mult_c": m}) for m in [2.0, 3.0]]
one_at_a_time += [(f"Cell Red < {c} DOI", {"cell_c": c}) for c in [3, 10]]
one_at_a_time += [("No model-support OOD trigger", {"model_ood": False})]
rows = []
for name, change in one_at_a_time:
    p = {**locked, **change}
    for t, f in a.groupby("target", sort=False):
        tt = tiers(f, **p)
        r, lo, hi = ratio_ci(f, tt, C.SEED + len(rows))
        rows.append(dict(variant=name, target=t, Green=int((tt == "Green").sum()), Amber=int((tt == "Amber").sum()),
                         Red=int((tt == "Red").sum()), changed_vs_locked=int((tt != f.warning_tier).sum()),
                         Amber_MAE=pub_mae(f[tt == "Amber"]), Red_MAE=pub_mae(f[tt == "Red"]),
                         Green_MAE=pub_mae(f[tt == "Green"]), ratio=r, ratio_lo=lo, ratio_hi=hi))
S = pd.DataFrame(rows)
S.to_csv(R / "results/warning_sensitivity_oneway.csv", index=False)
pd.set_option("display.width", 220)
print(S.round(3).to_string())

# joint grid: how often does each record keep its tier?
grid = list(itertools.product([25, 50, 100, 150], [0.90, 0.95, 0.99], [2.0, 2.5, 3.0], [3, 5, 10]))
stab = []
for t, f in a.groupby("target", sort=False):
    same = np.zeros(len(f))
    for g, o, m, c in grid:
        tt = tiers(f, green_doi=g, ood_c=o, ood_m=min(o, 0.90), mult_c=m, mult_m=1.5, cell_c=c, cell_s=max(c, 10))
        same += (tt.to_numpy() == f.warning_tier.to_numpy())
    stab.append(dict(target=t, grid_size=len(grid), mean_fraction_same_tier=float(np.mean(same / len(grid))),
                     records_same_in_all=int((same == len(grid)).sum()), records=len(f)))
pd.DataFrame(stab).to_csv(R / "results/warning_sensitivity_grid_stability.csv", index=False)
print(pd.DataFrame(stab))
