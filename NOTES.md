# NOTES — YMS Financials Assignment (Nifty-50 >2% move)

## Result (genuine, run with the official evaluator)
| Evaluation | Precision | Recall | Score | Pass |
|---|---|---|---|---|
| Held-out test dates (`run_evaluation.py . --data evaluator/data`), run **once** after freezing | 0.710 | 0.177 | **0.6365** | PASS (125 TP / 51 FP, 41 dates, 0 failed dates) |
| Practice on train dates (in-sample for the final model, so only an interface check) | 0.823 | 0.229 | 0.707 | PASS |

The honest generalisation estimates from train-only walk-forward / blocked validation are in the tables below.
The threshold is deliberately conservative (it flags only ~9% of rows), which costs recall and therefore score.

## Data analysis (train dates only)
* 4,850 rows = 97 dates x 50 stocks, 41.2% positives. Base rate is strongly regime-dependent: monthly 67% (Mar) -> 18% (Aug) -> 46% (Oct);
  the daily share of stocks moving has sd 0.22 and lag-1 autocorrelation 0.56. Per-stock base rates range 18%-69%.
* Missing: `pclose`, `phi/plo`, `vix*` are blank on the 29 train dates that follow a test day (masked by the task), `phi/plo` also blank when
  the previous day was incomplete. Inferred from `data/` itself (all-NaN dates); evaluator files were never read during development.
* Single-feature AUC: `vix` 0.71, `vix_zscore_smooth` 0.69, `vix_1m` 0.67, previous-day range 0.65, volume ratio 0.53.
* Regime drift: at the same implied vol, move rates were much higher in Mar-May than later (e.g. implied daily sd 1.5-1.8%: 51% vs 36%).
* The previous day's realised move can be rebuilt from info files alone (day D's `phi/plo/pclose` = previous session), so no label file is
  needed at prediction time. It is used only when the previous row really is the previous business day (a known data gap, e.g. 2026-09-01,
  is otherwise detected and left blank).

## Features (`features.py`, 108 candidates, 74 used by LightGBM, 33 by the logistic model)
All use only data dated <= D. A unit test confirmed that features for day D are identical whether or not later dates exist.
* Volatility: implied daily sd, `vix` vs 1m/3m/6m/1y averages, z-scores, spike (raw - smooth), `vix` vs own history.
* Previous-day behaviour: high-low range, up/down excursion, close location, previous realised max-move and whether it exceeded 2%, return.
* Volume: log traded value, previous value / 20-day median, vs own history.
* Stock history: rolling (3/5/10/20 rows) and expanding means of the above; realised-range / implied-vol ratios.
* Cross-section of the same pre-open file: ranks and ratios vs the market average of that day (regime-robust relative features).
* Tested but not used: market-level regime block (`mk_*`) and calendar features (weekday, days since previous date, days to monthly expiry, month end,
  in `user_historical_info.csv`): no gain or worse log-loss; a fold-safe per-stock prior: no gain. No external data was available offline.

## Validation (train dates only; labels of test dates never used)
1. **Walk-forward** (primary): expanding window, first 40 dates, then 8-date blocks, 7 folds, scored on the later blocks only on dates with complete info.
2. **Blocked CV** (diagnostic): contiguous 6-date blocks assigned cyclically to 5 folds, no shuffling, because the real test dates are interleaved with
   training dates. Not used as the primary criterion. Walk-forward is pessimistic here (model is fitted on a stale regime: mean predictions 0.49 vs actual 0.31 in the first fold).

Model comparison, same 74 features, rows flagged = top 12% of out-of-fold rows (walk-forward base rate 0.31, blocked 0.43):

| Model | WF AUC | WF logloss | WF prec / rec / score | Blocked AUC | Blocked prec / rec / score |
|---|---|---|---|---|---|
| Logistic regression | 0.650 | 0.598 | 0.496 / 0.193 / 0.597 | 0.722 | 0.725 / 0.203 / 0.664 |
| Random forest | 0.675 | 0.581 | 0.564 / 0.220 / 0.637 | 0.737 | 0.767 / 0.214 / 0.683 |
| Extra trees | 0.673 | 0.581 | 0.556 / 0.217 / 0.632 | 0.728 | 0.703 / 0.197 / 0.654 |
| HistGradientBoosting | 0.678 | 0.580 | 0.547 / 0.213 / 0.627 | 0.733 | 0.735 / 0.205 / 0.669 |
| XGBoost | 0.673 | 0.584 | 0.534 / 0.208 / 0.620 | 0.732 | 0.757 / 0.212 / 0.679 |
| LightGBM | 0.672 | 0.583 | 0.551 / 0.215 / 0.630 | 0.731 | 0.762 / 0.213 / 0.681 |
| CatBoost | 0.666 | 0.587 | 0.538 / 0.210 / 0.622 | 0.728 | 0.740 / 0.207 / 0.671 |
| **Final: 5-seed LightGBM + logistic (R1 features), 50/50** | 0.679 | 0.579 | 0.547 / 0.213 / 0.627 | 0.737 | 0.745 / 0.208 / 0.673 |

Differences between the tree models are within noise (the walk-forward set is 39 independent days). I chose the blend because it had the best
log-loss in both schemes and is built from two structurally different models. Hyper-parameters (LightGBM: 8 leaves, depth 3, 150 trees, min 120 samples
per leaf, colsample 0.6) came from a small grid judged on log-loss/AUC in both schemes, not on the precision bar. Flat surface: the signal is modest (AUC ~0.68-0.74).
Honest caveat: in the calm walk-forward regime the model is not better than ranking by `vix_zscore_smooth` alone (AUC 0.70), while in the blocked scheme it is clearly better (0.737 vs 0.69).

## Threshold (0.66)
Chosen on train-only out-of-fold predictions with a pre-declared rule, `research/thr.py`: randomly draw 28 of the 68 out-of-fold days, keep "calm" draws
(base rate 30-38%, a stress scenario since the task says test is calmer than train), and among thresholds with P(precision <= 0.60) <= 10% take the highest mean score.
At 0.66: calm-draw precision 0.68 (5th percentile 0.59), P(fail) 6.8%, walk-forward precision 0.63. Lower thresholds scored higher on average but failed the
precision bar too often. The test labels played no part. Trade-off to know about: this is a conservative, pass-first choice. A riskier threshold would raise
the expected score and also the chance of failing the 60% bar; it should be chosen from train-only evidence like the table in `research/thr_table.csv`, never from test results.

## Leakage controls
* Features: row-local, backward-looking per stock, or same-date cross-section (verified by a truncation test). `predict.py` also drops info rows dated after `--date`.
* Training/selection used only `data/historical_info` and `data/train_labels.csv`; `evaluator/data` and `baselines.py` were not opened during development.
* Model frozen (md5 recorded) before the single test run. No tuning followed it.
* Caveat inherent to the task design: the final model is fitted on all 97 train dates, some dated after some test dates (the split is random by date). No test label is involved.

## Files
`predict.py` (entry point), `features.py`, `model_runtime.py` (pure-Python LightGBM-tree + logistic inference, verified to 1e-16 against the libraries, so grading
needs only numpy/pandas), `model_config.json`, `model_lgbm.json`, `model_logreg.json`, `prepare_user_historical_info.py`, `user_historical_info.csv`,
`train_final.py` (re-fits the frozen model), `research/` (all experiment scripts), `requirements.txt`.
If the model files cannot be loaded, `predict.py` falls back to a simple VIX rule so a date never gets zero predictions.
