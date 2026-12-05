# Lazada daily model comparison implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline. Track the steps below; user authorized execution of the preceding daily experiment proposal.

**Goal:** Train and evaluate daily Lazada baselines, OLS, ARIMAX, XGBoost, LSTM and Transformer on identical frozen test observations, producing reproducible metrics and scientific charts.

**Architecture:** An additive research package adapts daily data and reuses the project's OLS estimator, ARIMAX estimator/inference, and configurable sequence network. Existing weekly experiments, serving models and Word reports remain unchanged. Outputs use immutable input snapshots and source/config identities, resumable completed units and neural epoch checkpoints.

**Tech Stack:** Existing comparison Python environment, pandas, numpy, statsmodels, XGBoost, PyTorch, Matplotlib.

**Spec:** User's immediately preceding daily benchmark proposal and execution request; decisions below make its evaluation contract concrete.

## Global constraints and design

- Work additively in the current user checkout; no branch switch, worktree, commit or deployment is needed to run this local experiment.
- Daily quantity is `daily_sold`; price is VND. Never derive quantity from cumulative sold counts.
- Clean invalid observations, deduplicate SKU/calendar day by latest timestamp. Missing dates remain missing, never zero-filled.
- Calendar split: floor(70% N) training days, floor(85% N) cumulative validation days; final remainder test. No train+validation refit.
- Select SKU using training only: at least 14 observed train days and at least one complete seven-day training history window. Retain constant-price/zero-demand SKUs in main evaluation.
- A forecast requires an observed target and all seven immediately preceding calendar days observed, with positive prices. Freeze the same rows for every method; export excluded coverage and daily counts.
- Forecast one day ahead, conditional on the observed target-day price. Previous test labels may be history once that date has passed. No current/future quantity in features.
- Primary targets and metrics use original quantities. No spike capping in the primary run. Log transforms are reversed before scoring. The new daily results cannot be directly compared with earlier three-day scores.
- Two deterministic baselines: previous day and mean seven days. OLS and ARIMAX fit per SKU; explicit mean-seven fallback when unavailable. Report native-model coverage and an additional common native-fitted subset table.
- XGBoost and neural methods pool SKUs. XGBoost candidates depths 2/3 and trees 100/300, LR .05; select by raw validation RMSE at seed 42, then freeze config for seeds 42,123,456,789,1024.
- LSTM: one layer, hidden 32. Transformer: width 32, two encoders, four heads, dropout .1. Reuse SequenceForecaster with SKU embedding 8. Inputs are train-standardized log quantity/log price history plus target log price, weekday/month cyclic features and trend. Target train-standardized log quantity. LR candidates .001/.0003, batch 256, max 80 epochs, min 10, patience 10, Adam; select by raw validation RMSE at seed 42. Other seeds use selected LR and validation early stopping. No claim of reproducing the Song architecture or of proven market pricing uplift.
- Export raw MAE, RMSE, WAPE, R2, log MAE, bias, positive-label MAPE and per-SKU metrics; report stochastic mean/sample SD without duplicating deterministic scores.
- Bootstrap or statistical significance claims are not required; only five model seeds and a short fixed period are available.
- Save raw predictions, models, epoch histories, config trials, per-SKU scores, manifests and PNG/SVG figures. Retain data/source hashes and verify score recomputation and exact key coverage.

## Review focus

- Calendar holes: never compress time when forming lags; test a missing day exclusion.
- Leakage: changing future labels must not affect past windows or train scalers; test explicitly.
- Price-constant SKUs: model fallback and native coverage must be visible; test unavailable estimator handling.
- Outliers: main scores use original uncapped labels; test numeric expected errors.
- Resume: mismatched input/config/source rejects reuse; neural interrupted run resumes optimizer and RNG without losing best validation model; test identity and continuation.

## Tasks

### 1 Data and metric contract
- [x] Write failing tests in experiments/test_lazada_daily.py for calendar splits, missing windows, train-only scalers, original-scale errors and identity checks.
- [x] Implement experiments/lazada_daily/data.py and protocol.json; freeze input/source snapshots and row keys.
- [x] Run the contract tests and inspect actual missing-date coverage.

### 2 Model training and resumption
- [x] Add a neural checkpoint continuation test.
- [x] Implement models.py, reuse existing project estimators and SequenceForecaster, save native-fit coverage/fallbacks and best/last checkpoints.
- [x] Implement run.py and __main__.py with completed-unit reuse, frozen validation selection, exact prediction coverage and independent metric verification.
- [x] Run tests, then execute all seven method families over the frozen data; five seeds for stochastic methods.

### 3 Evidence and visualization
- [x] Implement charts.py: score comparison, error distribution, observed/predicted examples selected by train volume, training curves and data availability/quantity histograms.
- [x] Independently recompute metrics from prediction CSVs and check native subset keys.
- [x] Inspect the charts; document scope, daily gaps, conditional-price assumption, tuning and resume commands in experiments/lazada_daily/README.md.

## Execution ledger

- Initial checkout clean on branch Hung. Existing ML environment has CUDA PyTorch and required packages; no Python training processes visible via Get-Process. CIM command-line inventory is restricted.
- Source contains a missing calendar day near the end and a first day with missing labels. Use the complete calendar range after cleaning, not a compressed list of observed dates.
- User requested running, so proceed inline under existing authorization without an additional plan approval or worktree flow.

- Completed: seven method families, 19 method/seed units, 489 exact common test keys over 136 SKUs, uncapped raw labels. Actual scored target dates are November 16–20; November 21 is missing and November 22 lacks complete history.
- Fresh review found one early-stop checkpoint boundary bug. A regression failed before the fix and passed after it. Preserved first-run v1 and reran full experiment under v2 source identity; all 19 prediction files identical.
- Nine experiment contract tests plus fourteen existing engine tests passed with TEMP/TMP redirected inside workspace (the host sandbox denies atomic replaces in its default virtual temp directory).
- Repeated train invocation reused completed units; all 51 model/prediction hashes unchanged. Verification complete and six PNG/SVG figure pairs reviewed.
- Added explicitly post-hoc zero-prediction sanity reference after inspecting v1, not used for tuning. MAE of zero predictor is lower than Transformer because the test is 81.8 percent zeros; Transformer has lower RMSE.
- Final outputs: experiments/artifacts/lazada_daily_v2. No Word report, weekly pipeline or serving code changed. No commit or push requested or performed.
