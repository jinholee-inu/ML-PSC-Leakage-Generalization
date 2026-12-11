# Revision analyses (PHYSSCR-158384, first revision)

This folder contains the code, results, and figures for the analyses added in response to the
reviewers of *Publication Leakage and Temporal Generalization in Machine Learning for Perovskite
Solar Cells* (Physica Scripta, PHYSSCR-158384). Each analysis is described in Supplementary Methods
S2–S9 of the revised manuscript. Everything outside this folder belongs to the original analysis
and is unchanged.

All revision analyses reuse the frozen cohort (`data/final_cohort_index.csv`, 33,175 devices,
6,368 DOI groups), the frozen split manifest (`data/split_manifest.csv`), and the unchanged
feature builder (`code/psc_baseline_validation.py`). Before any new analysis, the archived
Elastic Net, Random Forest, and CatBoost predictions were regenerated and agreed with the
archived values to within 1e-13. The selection rules were fixed before any new model was
evaluated on the 2019–2021 holdout (`PROTOCOL.md`).

## Contents

```text
revision/
├── README.md            this file
├── PROTOCOL.md          selection rules fixed before the new analyses
├── requirements.txt     pinned software versions
├── code/                analysis scripts (run from this folder)
│   ├── paths.py         repository-relative paths
│   ├── check_inputs.py  checks that all inputs are present
│   └── run_all.sh       re-runs the whole chain in order
├── results/             outputs (CSV); results/tuning/ holds per-partition tuning outputs
└── figures/             revised Figures 2 and 6 and Supplementary Figures S9–S13
```

Supplementary figure files: `Figure_S_temporal` = Figure S9, `Figure_S_uq` = Figure S10,
`Figure_S_catpd` = Figure S11, `Figure_S_warning` = Figure S12, `Figure_S_models` = Figure S13.

## How to reproduce

1. Install Python 3.12 and the pinned packages:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r revision/requirements.txt
   ```

2. Place the 31 March 2022 Perovskite Database snapshot at
   `data/Perovskite_database_content_all_data.csv`. It is not redistributed here. Its SHA-256
   checksum is recorded in `data/source_snapshot.json`
   (`9d30614b3a9228f2d66d4b09791e3210316fb717a17c11d3b70f18302ff074bb`).

3. Check the inputs:

   ```bash
   cd revision/code
   python check_inputs.py
   ```

4. Run everything (about 13 hours on four CPU cores, almost all of it in `tune.py`):

   ```bash
   bash run_all.sh
   ```

   Individual steps can be run on their own in the order listed in `run_all.sh`. The scripts
   that only summarize existing outputs (for example `compile_tuned.py`, `highpce_decomp.py`,
   `uq_utility.py`, `warning_sensitivity.py`, `cb_policy.py`, and the figure scripts) take
   seconds and reproduce the CSV files in `results/` byte for byte.

## Analyses, scripts, and outputs

| Manuscript item | Script(s) | Main output(s) in `results/` |
|---|---|---|
| Reproduction of the archived models (Supplementary Methods S9) | `repro_baseline.py`, `repro_catboost.py`, `check_repro.py` | `preds_baseline.csv.gz`, `preds_cb_repro_*.csv.gz`, `cb_repro_selection_*.csv`, `repro_baseline_metrics.csv` |
| Row-wise inflation CIs (Figure 2c) | `inflation_ci.py` | `publication_leakage_inflation_repro.csv` |
| Equal-budget model comparison (Section 3.3, Tables S1–S2, Figure S13) | `tune.py`, `models.py`, `compile_tuned.py`, `paired_extra.py` | `tuning/`, `model_comparison_metrics.csv`, `model_comparison_paired.csv`, `model_comparison_paired_extra.csv` |
| Per-year results (Table S3) | `per_year.py` | `chrono_per_year.csv`, `chrono_per_year_paired.csv` |
| Rolling-origin and recipe-linked validation (Section 3.1, Figure S9c,d, S5) | `temporal_dependence.py`, `summ_temporal.py` | `rolling_metrics.csv`, `rolling_paired.csv`, `recipe_groups.csv`, `recipe_grouped_metrics.csv` |
| Sample weights vs target standardization (Table S4, S4) | `weight_scale.py` | `preds_weight_scale.csv.gz` |
| Sources of the high-PCE bias (Section 3.3, Figure S9a,b) | `highpce_decomp.py` | `highpce_decomposition.csv` |
| Conditional coverage, selective prediction, screening (Section 3.4, Figure S10) | `uq_utility.py` | `uq_conditional_calibration.csv`, `uq_selective_subgroups.csv`, `uq_screening.csv` |
| Standard split CQR (Section 2.4, S3) | `cb_cqr_split.py`, `cb_cqr_split_grouped.py` | `cb_split_cqr_chrono.csv.gz`, `cb_split_cqr_grouped.csv.gz`, `cb_calibration2018_halfwidth.csv` |
| Categorical partial dependence (Section 3.5, Figure S11, S6) | `categorical_pd.py` | `categorical_pd_summary.csv`, `categorical_pd_ice.csv.gz`, `categorical_support.csv` |
| Warning-policy sensitivity and CatBoost re-estimation (Section 3.7, Figure S12, S8) | `warning_sensitivity.py`, `cb_policy.py`, `figS_warning.py` | `warning_sensitivity_oneway.csv`, `warning_sensitivity_grid_stability.csv`, `cb_policy_assignments.csv`, `cb_policy_ratio_ci.csv` (written by `figS_warning.py`) |
| Revised figures | `fig2.py`, `fig6.py`, `figS_*.py` | `../figures/` |

The corrected axis titles of Figure 4a and the corrected labels of Figure 1 were applied directly
to the published figure images and have no separate script.

## Notes

- Random seeds are fixed (bootstrap seed 20260826; tuning configurations drawn once with a fixed
  seed). Paired comparisons use 1,000 DOI-cluster bootstrap replicates.
- Results were produced on Linux with four CPU cores. Tree models and boosting libraries are
  deterministic with fixed seeds; the MLP may differ in the last digits on other hardware.
- `tune.py` skips a family–partition pair whose prediction file already exists. Delete
  `results/tuning/pred_<family>_<partition>.csv.gz` to rerun it.
