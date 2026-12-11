#!/bin/bash
# Re-runs the complete revision analysis chain in the order used for the manuscript.
# Total run time on 4 CPU cores: about 13 hours, almost all of it in tune.py.
# Every step writes to ../results and ../figures; finished tuning jobs are skipped on re-run.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY check_inputs.py
# 1. Reproduce the archived models
$PY repro_baseline.py          # Elastic Net / Random Forest, all splits and weightings
$PY repro_catboost.py chrono   # CatBoost point model; must match archive to < 1e-12
$PY repro_catboost.py grouped
$PY check_repro.py
$PY inflation_ci.py            # row-wise inflation CIs (Figure 2c)
# 2. Equal-budget model comparison (Table S1, S2, Figure S13)
for part in chrono g1 g2 g3 g4 g5; do
  for fam in "CatBoost" "Random Forest" "XGBoost" "LightGBM" "MLP"; do
    $PY tune.py "$fam" "$part"
  done
done
$PY compile_tuned.py
$PY paired_extra.py
# 3. Temporal representativeness and recipe-linked grouping (Table S3, Figure S9c,d)
$PY per_year.py
$PY temporal_dependence.py both
$PY summ_temporal.py
# 4. Sample weights versus target standardization (Table S4)
$PY weight_scale.py
# 5. Sources of the high-PCE bias (Figure S9a,b)
$PY highpce_decomp.py
# 6. Uncertainty: conditional coverage, selective prediction, screening, split CQR (Figure S10)
$PY uq_utility.py
$PY cb_cqr_split.py
$PY cb_cqr_split_grouped.py
# 7. Categorical partial dependence (Figure S11)
$PY categorical_pd.py
# 8. Warning-policy sensitivity and CatBoost re-estimation (Figure S12)
$PY warning_sensitivity.py
$PY cb_policy.py
# 9. Figures
$PY fig2.py; $PY fig6.py
$PY figS_temporal.py; $PY figS_uq.py; $PY figS_catpd.py; $PY figS_warning.py; $PY figS_models.py
echo "Done."
