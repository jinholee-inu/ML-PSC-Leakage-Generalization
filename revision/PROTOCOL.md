# Pre-specified protocol for revision analyses (PHYSSCR-158384)

Written 2026-12-08 before any new model was evaluated on the 2019–2021 holdout.
All analyses reuse the frozen cohort (33,175 records, 6,368 DOI groups), the frozen split
manifest, the original feature builder/preprocessor, and the original metrics.
No test outcome is used for any selection, calibration or adjustment.

## General rules
- Training weights: full inverse-DOI (primary, as for CatBoost in the manuscript) unless the
  analysis is about weighting. Weighted target standardisation as in the original code.
- Hyperparameter selection for every tuned model: inside the outer training partition only,
  2 inner DOI-grouped folds (sklearn GroupKFold, as in the original CatBoost code),
  criterion = mean over the four targets of publication-balanced MAE / training SD
  (identical to the original CatBoost criterion). Boosting iterations by early stopping on the
  inner validation fold; final iterations = median best iteration (as original).
- Search budget: identical number of random configurations (N=40) per model family,
  drawn once with a fixed seed from pre-declared spaces (below), plus the original setting
  where one exists. The same configurations are evaluated for every outer partition.
- Chronological outer partition: train <=2018, test 2019–2021, evaluated once.
  DOI-grouped outer partition: the frozen 5 folds (nested tuning per fold).
- Metrics: device-level and publication-balanced R2, MAE, RMSE; mean bias for measured
  PCE >= 20%; paired DOI-cluster bootstrap (1,000 replicates) for model differences.
- Results are reported as obtained, including if CatBoost is not the best model.

## A. Model comparison (R2-Q2, R2-Q3, R1-2, R3-3, R3-10)
Models: Elastic Net, RF, CatBoost (MultiRMSE, 4 targets), XGBoost (hist, per target),
LightGBM (gbdt, per target), MLP (two hidden layers, standardised inputs, early stopping).
Spaces:
- CatBoost: depth {4..10}, learning_rate log-U[0.02,0.2], l2_leaf_reg log-U[1,30],
  rsm U[0.2,0.8], subsample U[0.6,1.0], iterations <=2000 with early stopping (60).
- RF: n_estimators {120,300,500}, max_features {0.1,0.2,0.35,0.5,0.7,1.0},
  min_samples_leaf {1,2,5,10}, max_samples {0.5,0.8,1.0}.
- XGBoost: max_depth {3..10}, eta log-U[0.02,0.2], min_child_weight log-U[1,20],
  subsample U[0.6,1], colsample_bytree U[0.3,1], lambda log-U[0.1,30], <=2000 rounds, ES 60.
- LightGBM: num_leaves {15,31,63,127,255}, learning_rate log-U[0.02,0.2],
  min_child_samples {5,10,20,50,100}, feature_fraction U[0.3,1], bagging_fraction U[0.6,1],
  lambda_l2 log-U[0.1,30], <=2000 rounds, ES 60.
- MLP: hidden sizes {(256,128),(512,256),(128,64)}, alpha log-U[1e-5,1e-2],
  learning_rate_init log-U[3e-4,3e-3], batch 256, early stopping on an internal 10% split.
Also report RF/CatBoost at the original fixed settings (manuscript values).

## B. High-PCE underprediction decomposition (R1-2, R3-7, R3-12)
On the same 529 future records with measured PCE >= 20%:
1. Temporal training-distribution effect: DOI-grouped (contemporaneous publications available
   in training) vs chronological predictions for the same records, same model and weights.
2. Outcome-selection (regression-to-the-mean) component: bias conditional on measured value
   vs calibration conditional on predicted value (E[y | y_hat] by predicted-PCE bins).
3. Weighting and target scaling, separated (2x2): sample weights {none, full} x target
   standardisation statistics {unweighted, weighted}, for RF and CatBoost (original settings).
4. Extrapolation characteristics: model families from A (linear, NN, boosted/bagged trees),
   maximum prediction vs training maximum, fraction of predictions >= 20%.

## C. Categorical response analysis (R2-Q5, R3-11)
Partial dependence by intervention on raw fields of held-out chronological records (one record
per DOI, all 1,735 test DOIs), rebuilding features with the original builder and the
training-fitted preprocessor: HTL stack (top levels), ETL stack (top levels), A-site family
(MA, FA, Cs, FA/MA, FA/Cs, MA/Cs, FA/MA/Cs, with representative fractions). CatBoost and RF
(original settings). DOI-bootstrap 95% CI. Support (observed share) reported per level.

## D. Uncertainty usefulness (R1-3, R3-4, R3-5)
From the archived CatBoost/RF intervals: coverage and width conditional on predicted-PCE bins,
on composition family and historical-support bins; selective-prediction curves within
high-predicted-PCE and sparse families; screening utility (recall of measured >=20% devices
by interval upper bound vs point prediction). Standard split-CQR sensitivity for chronological
PCE (quantile model fitted <=2017, calibrated on 2018 and applied unchanged to 2019–2021).

## E. Warning thresholds (R1-4, R2-Q4, R3-13)
Sensitivity of tier assignments and Red/Amber error ratios to: Green DOI threshold
{25,50,57,75,100,150}, OOD percentile {P90,P95,P99}, interval multiplier {2.0,2.5,3.0},
composition-cell minimum {3,5,10}. CatBoost-specific variant using CatBoost leaf support and
CatBoost interval width with thresholds from <=2018 data only.

## F. Temporal representativeness (R2-Q1, R3-1, R3-2)
Per-year holdout metrics (2019, 2020; 2021 descriptive). Rolling-origin transfers with
original fixed hyperparameters: train <=Y, test Y+1, Y in {2015,2016,2017,2018,2019}
for RF (row-wise, grouped not repeated) and CatBoost. Lead-author-grouped CV as a coarser
dependence proxy if the field supports it.
