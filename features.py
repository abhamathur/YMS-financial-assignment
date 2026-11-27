"""Feature engineering shared by training (train_models.py) and inference (predict.py).

Every feature for a (date D, stock) row is computed from information dated <= D only:
  * columns of D's own info row (all known before 09:15 on D),
  * previous rows of the same stock (rolling / expanding statistics looking backwards),
  * same-date cross-sectional statistics (all 50 stocks' pre-open info of D),
  * calendar columns from user_historical_info.csv (weekday, gap since previous date, expiry distance).
No label file is used: yesterday's realised move is reconstructed from the info itself
(D's phi/plo are the previous session's high/low, D's pclose its close).
"""
import glob
import os

import numpy as np
import pandas as pd

SQ252 = np.sqrt(252.0)
KEYS = ['date', 'name']


def load_info_dir(directory):
    files = sorted(glob.glob(os.path.join(directory, '*_n50.info.csv')))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _dt(a):
    return pd.to_datetime(pd.Series(a).astype('Int64').astype(str), format='%Y%m%d', errors='coerce')


def build_features(info, user=None):
    """Return a DataFrame with keys + features, one row per (date, name) of `info`."""
    df = info.copy()
    df['date'] = df['date'].astype(int)
    df = df.sort_values(['name', 'date']).reset_index(drop=True)
    g = df.groupby('name', sort=False)

    # ---- row-level features (D's own pre-open info) ------------------------------------
    pc, hi, lo = df['pclose'], df['phi'], df['plo']
    df['ip'] = df['vix'] / 100.0 / SQ252 * 100.0            # implied daily sd, in %
    df['prev_range'] = (hi - lo) / pc * 100.0                # previous session high-low range, %
    df['prev_up'] = (hi - pc) / pc * 100.0                   # high above previous close (>=0)
    df['prev_dn'] = (pc - lo) / pc * 100.0
    df['prev_close_loc'] = (pc - lo) / (hi - lo)             # where the previous session closed in its range
    df['prev_skew'] = df['prev_up'] - df['prev_dn']
    df['log_pvol'] = np.log(df['pvolume'].clip(lower=1))
    df['log_mddv'] = np.log(df['mddv_20'].clip(lower=1))
    df['volr'] = df['pvolume'] / df['mddv_20']
    df['log_volr'] = np.log(df['volr'].clip(lower=1e-3))
    for w in ('1m', '3m', '6m', '1y'):
        df['vix_rel_' + w] = df['vix'] / df['vix_' + w]
    df['vix_1m_3m'] = df['vix_1m'] / df['vix_3m']
    df['zs_spike'] = df['vix_zscore_raw'] - df['vix_zscore_smooth']
    df['range_vs_ip'] = df['prev_range'] / df['ip']

    # ---- previous session's realised move, only when the previous row IS the previous session ----
    d_dt = _dt(df['date']).values.astype('datetime64[D]')
    prev_date = g['date'].shift(1)
    pd_dt = _dt(prev_date).values.astype('datetime64[D]')
    ok = ~np.isnat(pd_dt) & ~np.isnat(d_dt)
    bd = np.full(len(df), 99)
    bd[ok] = np.busday_count(pd_dt[ok], d_dt[ok])
    adjacent = pd.Series(bd == 1, index=df.index)
    pc_prev = g['pclose'].shift(1).where(adjacent)           # close of the session before the previous one
    df['prev_ret'] = (pc / pc_prev - 1.0) * 100.0
    df['prev_abs_ret'] = df['prev_ret'].abs()
    df['prev_mv'] = np.maximum(hi - pc_prev, pc_prev - lo) / pc_prev * 100.0   # = previous session's label (%)
    df['prev_moved'] = (df['prev_mv'] > 2.0).astype(float).where(df['prev_mv'].notna())
    df['prev_gapish'] = df['prev_mv'] - df['prev_range']     # <0 means range exceeded the close-to-close band

    # ---- stock history: rolling / expanding over previous rows (all dated <= D) ---------------
    roll_cols = ['prev_range', 'prev_mv', 'prev_moved', 'prev_abs_ret', 'log_volr', 'ip']
    for w in (3, 5, 10, 20):
        r = g[roll_cols].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        for c in roll_cols:
            df['%s_r%d' % (c, w)] = r[c]
    e = g[['prev_range', 'prev_moved', 'prev_abs_ret', 'ip', 'log_volr']].expanding(min_periods=1).mean() \
        .reset_index(level=0, drop=True)
    for c in e.columns:
        df[c + '_exp'] = e[c]
    df['ip_vs_roll10'] = df['ip'] / df['ip_r10']
    df['range_vs_exp'] = df['prev_range'] / df['prev_range_exp']
    df['pvol_vs_hist'] = df['log_volr'] - df['log_volr_exp']
    df['hist_count'] = g.cumcount()
    df['real_ip_r5'] = df['prev_mv_r5'] / df['ip_r5']              # realised / implied, recent
    df['real_ip_r10'] = df['prev_range_r10'] / df['ip_r10']
    df['real_ip_r20'] = df['prev_range_r20'] / df['ip_r20']
    df['ip_vs_exp'] = df['ip'] / df['ip_exp']

    # ---- market-wide (same-date cross-section) ---------------------------------------------
    mk_cols = ['vix', 'ip', 'prev_range', 'prev_ret', 'prev_abs_ret', 'prev_mv', 'prev_moved', 'log_volr',
               'vix_rel_1m', 'vix_rel_3m', 'vix_zscore_smooth', 'zs_spike']
    mk = df.groupby('date')[mk_cols].mean().add_prefix('mk_')
    mk['mk_range_wide'] = df.assign(w=(df['prev_range'] > 3.0).astype(float).where(df['prev_range'].notna())) \
        .groupby('date')['w'].mean()
    mk['mk_ret_pos'] = df.assign(w=(df['prev_ret'] > 0).astype(float).where(df['prev_ret'].notna())) \
        .groupby('date')['w'].mean()
    mk = mk.sort_index()
    for c in ['mk_vix', 'mk_prev_range', 'mk_prev_moved', 'mk_prev_abs_ret']:
        for w in (3, 10):
            mk['%s_r%d' % (c, w)] = mk[c].rolling(w, min_periods=1).mean()   # past dates only (index sorted)
    mk['mk_vix_vs_r10'] = mk['mk_vix'] / mk['mk_vix_r10']
    mk['mk_ip_r5'] = mk['mk_ip'].rolling(5, min_periods=1).mean()
    mk['mk_range_r5'] = mk['mk_prev_range'].rolling(5, min_periods=1).mean()
    mk['mk_real_ip'] = mk['mk_prev_range'] / mk['mk_ip']            # yesterday's realised range vs implied
    mk['mk_real_ip_r5'] = mk['mk_range_r5'] / mk['mk_ip_r5']        # recent realised vs implied (regime)
    mk['mk_moved_r5'] = mk['mk_prev_moved'].rolling(5, min_periods=1).mean()
    df = df.merge(mk.reset_index(), on='date', how='left')
    df['vix_vs_mk'] = df['vix'] / df['mk_vix']
    df['range_vs_mk'] = df['prev_range'] / df['mk_prev_range']
    df['ip_vs_mkr10'] = df['ip'] / df['mk_ip']
    for c in ('vix', 'prev_range', 'volr', 'ip_r10', 'prev_range_r10'):
        df['rk_' + c] = df.groupby('date')[c].rank(pct=True)

    # ---- user (calendar) features -----------------------------------------------------------
    if user is not None and len(user):
        u = user.copy()
        u['date'] = u['date'].astype(int)
        df = df.merge(u, on=KEYS, how='left')

    return df.sort_values(['date', 'name']).reset_index(drop=True)


def feature_columns(df, exclude_extra=()):
    drop = set(KEYS) | {'pclose', 'phi', 'plo', 'pvolume', 'mddv_20', 'vix_asof'} | set(exclude_extra)
    return [c for c in df.columns if c not in drop and df[c].dtype != object and str(df[c].dtype) != 'string']
