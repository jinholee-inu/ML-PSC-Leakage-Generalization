"""Shared loaders for the PHYSSCR-158384 revision analyses.

Uses the original (unchanged) feature builder and preprocessor from the archived
release (psc_baseline_validation.py, copied verbatim into this folder) so that
every revision model sees exactly the same inputs as the published models.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import paths
import psc_baseline_validation as base

ROOT = paths.REV          # revision outputs: ROOT/"results", ROOT/"figures"
DATA = paths.DATA
ARCH = paths.ARCH         # archived results of the original analyses
CACHE = paths.CACHE
TARGETS = list(base.TARGETS)  # PCE, Voc, Jsc, FF
CONFIG = base.ModelConfig()
SEED = CONFIG.seed


def load_all():
    """Return features, numeric feature names, targets, metadata, split manifest, raw."""
    pkl = CACHE / "loaded.pkl"
    if pkl.exists():
        with pkl.open("rb") as fh:
            return pickle.load(fh)
    raw = pd.read_csv(DATA / "Perovskite_database_content_all_data.csv",
                      usecols=base.RAW_REQUIRED, low_memory=False)
    cohort = pd.read_csv(DATA / "final_cohort_index.csv", low_memory=False)
    raw = cohort[["Ref_ID"]].merge(raw, on="Ref_ID", how="left", validate="one_to_one")
    meta = pd.DataFrame({
        "Ref_ID": raw["Ref_ID"],
        "doi_norm": base.normalize_doi(raw["Ref_DOI_number"]).astype(str),
        "publication_year": pd.to_datetime(raw["Ref_publication_date"], errors="raise").dt.year,
    })
    targets = pd.DataFrame(index=raw.index)
    for t, (src, _u) in base.TARGETS.items():
        targets[t] = pd.to_numeric(raw[src], errors="raise")
    targets["FF"] *= 100.0
    features, numeric = base.build_features(raw)
    split = pd.read_csv(DATA / "split_manifest.csv")
    assert split["Ref_ID"].equals(meta["Ref_ID"])
    assert split["doi_norm"].astype(str).eq(meta["doi_norm"]).all()
    assert len(meta) == 33175 and meta["doi_norm"].nunique() == 6368
    out = (features, numeric, targets, meta, split, raw)
    with pkl.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def partitions(split: pd.DataFrame, which=("grouped", "chrono")):
    """Yield (scheme, fold_label, seed_offset, train_idx, test_idx) on the frozen manifest."""
    if "row" in which:
        for f in sorted(split["row_random_fold"].unique()):
            yield ("Row-wise", f"fold_{f}", int(f),
                   np.flatnonzero(split["row_random_fold"].ne(f).to_numpy()),
                   np.flatnonzero(split["row_random_fold"].eq(f).to_numpy()))
    if "grouped" in which:
        for f in sorted(split["grouped_fold"].unique()):
            yield ("DOI-grouped", f"fold_{f}", int(f),
                   np.flatnonzero(split["grouped_fold"].ne(f).to_numpy()),
                   np.flatnonzero(split["grouped_fold"].eq(f).to_numpy()))
    if "chrono" in which:
        yield ("Chronological", "holdout_2019_onward", 2019,
               np.flatnonzero(split["chronological_role"].eq("train_through_2018").to_numpy()),
               np.flatnonzero(split["chronological_role"].eq("test_2019_onward").to_numpy()))


def encode(features, numeric, train_idx, test_idx, key: str | None = None):
    """Fit the original preprocessor on the training partition only."""
    if key is not None:
        p = CACHE / f"enc_{key}.pkl"
        if p.exists():
            with p.open("rb") as fh:
                return pickle.load(fh)
    proc = base.make_preprocessor(CONFIG, numeric)
    xtr = proc.fit_transform(features.iloc[train_idx])
    xte = proc.transform(features.iloc[test_idx])
    xtr = sparse.csr_matrix(xtr).astype(np.float32)
    xte = sparse.csr_matrix(xte).astype(np.float32)
    names = proc.get_feature_names_out()
    out = (xtr, xte, names, proc)
    if key is not None:
        with (CACHE / f"enc_{key}.pkl").open("wb") as fh:
            pickle.dump(out, fh)
    return out


def doi_weights(dois: pd.Series, exponent: float) -> np.ndarray:
    counts = dois.value_counts()
    raw = dois.map(counts).to_numpy(dtype=float) ** (-exponent)
    return raw / raw.mean()


def weighted_loc_scale(y, w):
    m = np.average(y, axis=0, weights=w)
    v = np.average((y - m) ** 2, axis=0, weights=w)
    s = np.sqrt(np.maximum(v, 0.0))
    return m, np.where(s > 0, s, 1.0)


def eval_weights(dois, lens):
    dois = pd.Series(np.asarray(dois))
    if lens == "device":
        return np.ones(len(dois))
    c = dois.value_counts()
    w = 1.0 / dois.map(c).to_numpy(dtype=float)
    return w / w.mean()


def metrics(y, p, w=None):
    y = np.asarray(y, float); p = np.asarray(p, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    m = np.average(y, weights=w)
    r = p - y
    sse = np.sum(w * r ** 2); sst = np.sum(w * (y - m) ** 2)
    return {"R2": 1 - sse / sst, "MAE": np.average(np.abs(r), weights=w),
            "RMSE": float(np.sqrt(np.average(r ** 2, weights=w))),
            "bias": np.average(r, weights=w)}


def cluster_stats(df, ycol="y_true", pcols=("y_pred",), lens="device"):
    """Per-DOI sufficient statistics for (weighted) R2/MAE/bias bootstraps."""
    w = eval_weights(df["doi_norm"], lens)
    d = pd.DataFrame({"doi": df["doi_norm"].to_numpy(), "w": w,
                      "wy": w * df[ycol].to_numpy(), "wy2": w * df[ycol].to_numpy() ** 2})
    for i, pc in enumerate(pcols):
        r = df[pc].to_numpy() - df[ycol].to_numpy()
        d[f"wa{i}"] = w * np.abs(r); d[f"ws{i}"] = w * r ** 2; d[f"wr{i}"] = w * r
    return d.groupby("doi", sort=False).sum().to_numpy()


def stats_to_metrics(tot, k):
    w, wy, wy2 = tot[0], tot[1], tot[2]
    sst = wy2 - wy * wy / w
    out = []
    for i in range(k):
        wa, ws, wr = tot[3 + 3 * i], tot[4 + 3 * i], tot[5 + 3 * i]
        out.append((1 - ws / sst, wa / w, wr / w))
    return out


def paired_bootstrap(df, pcols, lens="device", reps=1000, seed=SEED):
    """DOI-cluster bootstrap. Returns array reps x k x (R2, MAE, bias)."""
    st = cluster_stats(df, pcols=pcols, lens=lens)
    rng = np.random.default_rng(seed)
    n = len(st)
    out = np.empty((reps, len(pcols), 3))
    for b in range(reps):
        tot = st[rng.integers(0, n, n)].sum(axis=0)
        out[b] = np.array(stats_to_metrics(tot, len(pcols)))
    return out
