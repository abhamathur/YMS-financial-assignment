"""Pure-Python inference for the frozen models (no lightgbm / sklearn needed at prediction time)."""
import json
import math

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _walk(node, x):
    """node: float leaf, or [feature_idx, threshold, default_left, missing_type, left, right]."""
    while not isinstance(node, float):
        f, thr, dleft, mtype, left, right = node
        v = x[f]
        nan = v != v
        if mtype == 0 and nan:          # LightGBM missing_type None: NaN is treated as 0.0
            v, nan = 0.0, False
        if (mtype == 1 and (nan or abs(v) <= 1e-35)) or (mtype == 2 and nan):
            node = left if dleft else right
        else:
            node = left if v <= thr else right
    return node


def lgbm_raw(model, x):
    return sum(_walk(t, x) for t in model)


def predict_lgbm(models, X):
    """models: list of tree lists (one per seed); X: 2-D float array. Returns mean probability."""
    out = np.zeros(len(X))
    for i, row in enumerate(X):
        out[i] = np.mean([_sigmoid(lgbm_raw(m, row)) for m in models])
    return out


def predict_logreg(lr, X):
    X = np.array(X, dtype=float)
    med = np.array(lr['median'], dtype=float)
    X = np.where(np.isnan(X), med, X)
    Z = (X - np.array(lr['mean'])) / np.array(lr['scale'])
    z = Z @ np.array(lr['coef']) + lr['intercept']
    return 1.0 / (1.0 + np.exp(-z))


def load_models(path_prefix):
    with open(path_prefix + 'model_config.json') as f:
        cfg = json.load(f)
    with open(path_prefix + 'model_lgbm.json') as f:
        lg = json.load(f)
    with open(path_prefix + 'model_logreg.json') as f:
        lr = json.load(f)
    return cfg, lg, lr
