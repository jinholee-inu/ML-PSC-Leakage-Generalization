# Frozen analysis outputs

This directory contains compact, machine-readable outputs used to audit the manuscript results
and connect the recovered analysis stages.

Subdirectories:

- `catboost_recency/` — CatBoost point-model / temporal-recency predictions and summaries
- `uncertainty_rf/` — Random-Forest uncertainty/OOD predictions, calibration and verification
- `catboost_uncertainty/` — CatBoost quantile intervals, OOD diagnostics and verification
- `explainability_shap_ale/` — held-out SHAP/ALE values, summaries and verification
- `hierarchical/` — within-family hierarchical attribution values and verification
- `rf_catboost_comparison/` — RF–CatBoost robustness comparison tables and verification
- `composition_domain/` — composition-domain reliability outputs
- `sn_subgroup/` — Sn-only / mixed Pb–Sn subgroup and mixture-of-experts outputs
- `mixed_pb_sn_warning/` — locked Green/Amber/Red warning-policy outputs

The raw 31 March 2022 Perovskite Database snapshot is not redistributed. The final cohort,
frozen split assignments and source provenance are under `../data/`.

Large intermediate files that can be regenerated from the released code are not necessarily
duplicated here. The files in this directory are the compact frozen outputs most useful for
numerical reconciliation, figure reproduction and verification.
