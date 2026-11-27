#!/usr/bin/env python3
"""Fit the FROZEN final model on the 97 training dates and export it as JSON.

  python train_final.py --repo <kit dir containing data/> --out <submission dir>

Uses only data/historical_info and data/train_labels.csv. Never touches evaluator/data (test dates/labels).
Model = 0.5 * mean of 5 LightGBM seeds (74 features) + 0.5 * L2 logistic regression (33 relative features);
probability >= threshold (chosen by walk-forward / blocked stress analysis in research/) => predict a move.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features, feature_columns, load_info_dir
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

LGB_PARAMS = dict(n_estimators=150, num_leaves=8, max_depth=3, learning_rate=0.03, subsample=0.7, subsample_freq=1,
                  colsample_bytree=0.6, min_child_samples=120, reg_lambda=5, n_jobs=4, verbose=-1)
LR_C = 0.02
THRESHOLD = 0.66          # from research/thr.py (stress test on out-of-fold predictions, train dates only)
BLEND_W_LR = 0.5
R1 = ['vix_zscore_smooth', 'vix_zscore_raw', 'zs_spike', 'rk_vix', 'rk_prev_range', 'rk_volr', 'rk_ip_r10', 'rk_prev_range_r10',
      'vix_vs_mk', 'range_vs_mk', 'ip_vs_mkr10', 'vix_rel_1m', 'vix_rel_3m', 'vix_rel_6m', 'vix_rel_1y', 'vix_1m_3m', 'ip_vs_roll10',
      'ip_vs_exp', 'range_vs_exp', 'pvol_vs_hist', 'log_volr', 'prev_close_loc', 'prev_skew', 'range_vs_ip', 'real_ip_r5',
      'real_ip_r10', 'real_ip_r20', 'prev_moved_r5', 'prev_moved_r10', 'prev_moved_r20', 'prev_moved_exp', 'prev_range_exp',
      'prev_gapish']


def full_feature_list(F):
    allc = feature_columns(F, exclude_extra=['moved', 'y'])
    cal = ['weekday', 'days_since_prev', 'dom_frac', 'days_to_expiry', 'is_expiry_week', 'month_end']
    mkt = [c for c in allc if c.startswith('mk_') or c in ('vix_vs_mk', 'range_vs_mk', 'ip_vs_mkr10') or c.startswith('rk_')]
    hist = [c for c in allc if ('_r3' in c or '_r5' in c or '_r10' in c or '_r20' in c or c.endswith('_exp') or c in (
        'ip_vs_roll10', 'range_vs_exp', 'pvol_vs_hist', 'hist_count', 'real_ip_r5', 'real_ip_r10', 'real_ip_r20', 'ip_vs_exp')) and c not in mkt]
    base = [c for c in allc if c not in cal + mkt + hist]
    rel = ['vix_vs_mk', 'range_vs_mk', 'ip_vs_mkr10', 'rk_vix', 'rk_prev_range', 'rk_volr', 'rk_ip_r10', 'rk_prev_range_r10']
    return base + hist + rel


def compact_tree(node, feat_idx):
    if 'leaf_value' in node:
        return float(node['leaf_value'])
    mt = {'None': 0, 'Zero': 1, 'NaN': 2}[node['missing_type']]
    assert node['decision_type'] == '<='
    return [feat_idx[node['split_feature']], float(node['threshold']), 1 if node['default_left'] else 0, mt,
            compact_tree(node['left_child'], feat_idx), compact_tree(node['right_child'], feat_idx)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    info = load_info_dir(os.path.join(a.repo, 'data', 'historical_info'))
    lab = pd.read_csv(os.path.join(a.repo, 'data', 'train_labels.csv'))[['date', 'name', 'moved']]
    F = build_features(info).merge(lab, on=['date', 'name'])
    F['y'] = F['moved'].astype(int)
    cols = full_feature_list(F)
    lr_cols = [c for c in R1 if c in F.columns]
    assert len(lr_cols) == len(R1)
    print('rows', len(F), 'LGBM features', len(cols), 'LR features', len(lr_cols))

    trees = []
    for seed in range(5):
        m = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(F[cols], F['y'])
        d = m.booster_.dump_model()
        trees.append([compact_tree(t['tree_structure'], {i: i for i in range(len(cols))}) for t in d['tree_info']])
    pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=LR_C, max_iter=3000)).fit(F[lr_cols], F['y'])
    imp, sc, lrm = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    lr = dict(median=imp.statistics_.tolist(), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lrm.coef_[0].tolist(), intercept=float(lrm.intercept_[0]))
    cfg = dict(lgbm_features=cols, lr_features=lr_cols, blend_w_lr=BLEND_W_LR, threshold=THRESHOLD,
               train_dates=int(F['date'].nunique()), train_rows=int(len(F)))
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, 'model_config.json'), 'w'), indent=1)
    json.dump(trees, open(os.path.join(a.out, 'model_lgbm.json'), 'w'), separators=(',', ':'))
    json.dump(lr, open(os.path.join(a.out, 'model_logreg.json'), 'w'))
    # keep reference probabilities from the real libraries to verify the pure-python runtime
    ref = F[['date', 'name']].copy()
    ref['p_lgbm_ref'] = np.mean([lgb.LGBMClassifier(random_state=s, **LGB_PARAMS).fit(F[cols], F['y']).predict_proba(F[cols])[:, 1] for s in range(5)], axis=0)
    ref['p_lr_ref'] = pipe.predict_proba(F[lr_cols])[:, 1]
    ref.to_csv(os.path.join(a.out, '_ref_probs.tmp'), index=False)
    print('saved model files to', a.out, '| sizes (KB):', {f: os.path.getsize(os.path.join(a.out, f)) // 1024 for f in ('model_lgbm.json', 'model_logreg.json', 'model_config.json')})


if __name__ == '__main__':
    main()
