"""Uniform wrappers for the revision model comparison.

Every model receives the same training-fitted encoded matrix, standardised four-target
labels (PCE, Voc, Jsc, FF), and the same per-record training weights. Validation data
(when given) are an inner DOI-disjoint fold used only for early stopping.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

SEED = 20260826
ES_ROUNDS = 60


def sample_space(family: str, n: int, seed: int = SEED):
    """Pre-declared random search spaces (see protocol). Returns a list of dicts."""
    rng = np.random.default_rng(seed + sum(map(ord, family)))
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    out = []
    for i in range(n):
        if family == "CatBoost":
            c = dict(depth=int(rng.integers(4, 11)), learning_rate=lu(0.02, 0.2), l2_leaf_reg=lu(1, 30),
                     rsm=float(rng.uniform(0.2, 0.8)), subsample=float(rng.uniform(0.6, 1.0)), iterations=2000)
        elif family == "Random Forest":
            c = dict(n_estimators=int(rng.choice([120, 300, 500])),
                     max_features=float(rng.choice([0.1, 0.2, 0.35, 0.5, 0.7, 1.0])),
                     min_samples_leaf=int(rng.choice([1, 2, 5, 10])),
                     max_samples=float(rng.choice([0.5, 0.8, 1.0])))
        elif family == "XGBoost":
            c = dict(max_depth=int(rng.integers(3, 11)), eta=lu(0.02, 0.2), min_child_weight=lu(1, 20),
                     subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.3, 1.0)),
                     reg_lambda=lu(0.1, 30), n_rounds=2000)
        elif family == "LightGBM":
            c = dict(num_leaves=int(rng.choice([15, 31, 63, 127, 255])), learning_rate=lu(0.02, 0.2),
                     min_child_samples=int(rng.choice([5, 10, 20, 50, 100])),
                     feature_fraction=float(rng.uniform(0.3, 1.0)), bagging_fraction=float(rng.uniform(0.6, 1.0)),
                     lambda_l2=lu(0.1, 30), n_rounds=2000)
        elif family == "MLP":
            h = [(256, 128), (512, 256), (128, 64)][int(rng.integers(0, 3))]
            c = dict(hidden=h, weight_decay=lu(1e-5, 1e-2), lr=lu(3e-4, 3e-3), dropout=float(rng.choice([0.0, 0.1, 0.2])),
                     max_epochs=200)
        else:
            raise ValueError(family)
        c["config_id"] = f"{family[:3]}{i:02d}"
        out.append(c)
    return out


ORIGINAL = {
    "Random Forest": dict(n_estimators=120, max_features=0.35, min_samples_leaf=2, max_samples=0.8, config_id="RForig"),
}


class Model:
    """fit(...) returns best iteration (or None); predict(x) returns n x 4 standardised predictions."""

    def __init__(self, family: str, cfg: dict, seed: int):
        self.family, self.cfg, self.seed = family, dict(cfg), int(seed)

    # ------------------------------------------------------------------
    def fit(self, x, y, w, xva=None, yva=None, wva=None, n_iter=None):
        f, c = self.family, self.cfg
        if f == "Random Forest":
            from sklearn.ensemble import RandomForestRegressor
            self.m = RandomForestRegressor(n_estimators=c["n_estimators"], max_features=c["max_features"],
                                           min_samples_leaf=c["min_samples_leaf"],
                                           max_samples=None if c["max_samples"] >= 1.0 else c["max_samples"],
                                           bootstrap=True, random_state=self.seed, n_jobs=-1)
            self.m.fit(x, y, sample_weight=w)
            return None
        if f == "CatBoost":
            from catboost import CatBoostRegressor, Pool
            it = int(n_iter or c["iterations"])
            self.m = CatBoostRegressor(loss_function="MultiRMSE", eval_metric="MultiRMSE", iterations=it,
                                       depth=c["depth"], learning_rate=c["learning_rate"], l2_leaf_reg=c["l2_leaf_reg"],
                                       bootstrap_type="Bernoulli", subsample=c["subsample"], rsm=c["rsm"],
                                       random_strength=1.0, random_seed=self.seed, thread_count=-1,
                                       allow_writing_files=False, verbose=False)
            if xva is not None:
                self.m.fit(Pool(x, label=y, weight=w), eval_set=Pool(xva, label=yva, weight=wva),
                           use_best_model=True, early_stopping_rounds=ES_ROUNDS)
                return int(self.m.get_best_iteration()) + 1
            self.m.fit(Pool(x, label=y, weight=w))
            return None
        if f == "XGBoost":
            import xgboost as xgb
            self.m, best = [], []
            for j in range(y.shape[1]):
                p = dict(objective="reg:squarederror", tree_method="hist", max_depth=c["max_depth"], eta=c["eta"],
                         min_child_weight=c["min_child_weight"], subsample=c["subsample"],
                         colsample_bytree=c["colsample_bytree"], reg_lambda=c["reg_lambda"], nthread=4,
                         seed=self.seed + j, eval_metric="rmse")
                dtr = xgb.DMatrix(x, label=y[:, j], weight=w)
                if xva is not None:
                    dva = xgb.DMatrix(xva, label=yva[:, j], weight=wva)
                    b = xgb.train(p, dtr, num_boost_round=c["n_rounds"], evals=[(dva, "va")],
                                  early_stopping_rounds=ES_ROUNDS, verbose_eval=False)
                    best.append(b.best_iteration + 1)
                else:
                    nj = n_iter[j] if isinstance(n_iter, (list, tuple, np.ndarray)) else n_iter
                    b = xgb.train(p, dtr, num_boost_round=int(nj))
                self.m.append(b)
            return best if xva is not None else None
        if f == "LightGBM":
            import lightgbm as lgb
            self.m, best = [], []
            for j in range(y.shape[1]):
                p = dict(objective="regression", num_leaves=c["num_leaves"], learning_rate=c["learning_rate"],
                         min_child_samples=c["min_child_samples"], feature_fraction=c["feature_fraction"],
                         bagging_fraction=c["bagging_fraction"], bagging_freq=1, lambda_l2=c["lambda_l2"],
                         num_threads=4, seed=self.seed + j, deterministic=True, force_row_wise=True, verbose=-1)
                dtr = lgb.Dataset(x, label=y[:, j], weight=w, free_raw_data=False)
                if xva is not None:
                    dva = lgb.Dataset(xva, label=yva[:, j], weight=wva, reference=dtr)
                    b = lgb.train(p, dtr, num_boost_round=c["n_rounds"], valid_sets=[dva],
                                  callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
                    best.append(b.best_iteration)
                else:
                    nj = n_iter[j] if isinstance(n_iter, (list, tuple, np.ndarray)) else n_iter
                    b = lgb.train(p, dtr, num_boost_round=int(nj))
                self.m.append(b)
            return best if xva is not None else None
        if f == "MLP":
            return self._fit_mlp(x, y, w, xva, yva, wva, n_iter)
        raise ValueError(f)

    # ------------------------------------------------------------------
    def predict(self, x):
        f = self.family
        if f in ("Random Forest", "CatBoost"):
            p = np.asarray(self.m.predict(x), float)
            return p.reshape(len(p), -1)
        if f == "XGBoost":
            import xgboost as xgb
            d = xgb.DMatrix(x)
            return np.column_stack([b.predict(d) for b in self.m])
        if f == "LightGBM":
            return np.column_stack([b.predict(x) for b in self.m])
        if f == "MLP":
            return self._pred_mlp(x)

    # ------------------------------------------------------------------
    def _dense(self, x):
        x = x.toarray() if sparse.issparse(x) else np.asarray(x)
        return np.asarray(x, np.float32)

    def _fit_mlp(self, x, y, w, xva, yva, wva, n_iter):
        import torch
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        torch.set_num_threads(4)
        c = self.cfg
        X = torch.from_numpy(self._dense(x)); Y = torch.from_numpy(np.asarray(y, np.float32))
        W = torch.from_numpy(np.asarray(w, np.float32))
        h1, h2 = c["hidden"]
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], h1), torch.nn.ReLU(), torch.nn.Dropout(c["dropout"]),
                                  torch.nn.Linear(h1, h2), torch.nn.ReLU(), torch.nn.Dropout(c["dropout"]),
                                  torch.nn.Linear(h2, Y.shape[1]))
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        g = torch.Generator().manual_seed(self.seed)
        epochs = int(n_iter or c["max_epochs"])
        if xva is not None:
            XV = torch.from_numpy(self._dense(xva)); YV = torch.from_numpy(np.asarray(yva, np.float32))
            WV = torch.from_numpy(np.asarray(wva, np.float32))
        best, best_ep, bad, state = np.inf, 0, 0, None
        n = X.shape[0]
        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, 256):
                idx = perm[s:s + 256]
                loss = (W[idx, None] * (net(X[idx]) - Y[idx]) ** 2).sum() / (W[idx].sum() * Y.shape[1])
                opt.zero_grad(); loss.backward(); opt.step()
            if xva is not None:
                net.eval()
                with torch.no_grad():
                    vl = float((WV[:, None] * (net(XV) - YV) ** 2).sum() / (WV.sum() * YV.shape[1]))
                if vl < best - 1e-6:
                    best, best_ep, bad = vl, ep, 0
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 15:
                        break
        if state is not None:
            net.load_state_dict(state)
        self.m = net
        return best_ep if xva is not None else None

    def _pred_mlp(self, x):
        import torch
        self.m.eval()
        with torch.no_grad():
            return self.m(torch.from_numpy(self._dense(x))).numpy().astype(float)
