#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Writes <out-dir>/<YYYYMMDD>.predictions.csv with columns name,prediction (True/False), one row per stock
in that day's info file.

Method (see NOTES.md): features built ONLY from info files dated <= --date (own-stock history, same-day
cross-section, implied vs realised volatility), then a frozen blend of 5 LightGBM models and a logistic
regression (parameters in model_*.json, evaluated in pure Python/numpy), thresholded at model_config.json.
No label file and no later-dated data is read; rows dated after --date are dropped defensively.
--user-historical-info is accepted for interface compatibility; the final model uses no feature from it
(calendar features were tested on training dates and did not help).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fallback(today):
    """Rule-of-thumb used only if the model cannot run: very high VIX z-score or very high implied volatility."""
    out = []
    for r in today:
        z, vix = num(r.get('vix_zscore_smooth')), num(r.get('vix'))
        out.append(dict(name=r['name'], prediction=bool((z is not None and z > 1.3) or (vix is not None and vix > 38))))
    return out


def model_predictions(a, today):
    import pandas as pd
    from features import build_features, load_info_dir
    from model_runtime import load_models, predict_lgbm, predict_logreg
    info = load_info_dir(a.historical_info)
    info = info[info['date'].astype(int) <= int(a.date)]                      # never look past the target date
    feats = build_features(info)
    cfg, lg, lr = load_models(HERE + os.sep)
    day = feats[feats['date'] == int(a.date)].set_index('name')
    names = [r['name'] for r in today]
    day = day.reindex(names)
    p_gb = predict_lgbm(lg, day[cfg['lgbm_features']].to_numpy(dtype=float))
    p_lr = predict_logreg(lr, day[cfg['lr_features']].to_numpy(dtype=float))
    p = (1 - cfg['blend_w_lr']) * p_gb + cfg['blend_w_lr'] * p_lr
    return [dict(name=n, prediction=bool(pp >= cfg['threshold'])) for n, pp in zip(names, p)], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    with open(os.path.join(a.historical_info, a.date + '_n50.info.csv'), newline='') as f:
        today = list(csv.DictReader(f))
    try:
        rows, _ = model_predictions(a, today)
    except Exception as e:                                   # never leave a date without predictions
        print('model failed (%r); using fallback rule' % (e,), file=sys.stderr)
        rows = fallback(today)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
