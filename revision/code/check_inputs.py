"""Check that every input needed by the revision analyses is present before running them."""
import hashlib, json, sys
import paths

ok = True
def need(p, what):
    global ok
    if p.exists():
        print(f"  OK       {p.relative_to(paths.REPO)}")
    else:
        ok = False; print(f"  MISSING  {p.relative_to(paths.REPO)}   ({what})")

print("Repository root:", paths.REPO)
print("Frozen data:")
need(paths.DATA / "final_cohort_index.csv", "frozen cohort index")
need(paths.DATA / "split_manifest.csv", "frozen split manifest")
raw = paths.DATA / "Perovskite_database_content_all_data.csv"
need(raw, "31 March 2022 Perovskite Database snapshot; download separately, not redistributed")
if raw.exists():
    snap = json.load(open(paths.DATA / "source_snapshot.json"))
    h = hashlib.sha256(open(raw, "rb").read()).hexdigest()
    same = h == snap["raw_sha256"]; ok &= same
    print(f"  raw SHA-256 {'matches' if same else 'DOES NOT MATCH'} source_snapshot.json")
print("Archived code:")
need(paths.REPO / "code" / "psc_baseline_validation.py", "original feature builder")
need(paths.REPO / "code" / "catboost" / "catboost_recency_analysis.py", "original CatBoost code")
print("Archived results of the original analyses:")
for rel in ["catboost_recency/catboost_recency_predictions.csv.gz",
            "catboost_uncertainty/catboost_uncertainty_ood_predictions.csv.gz",
            "catboost_uncertainty/catboost_uncertainty_calibration_diagnostics.csv",
            "uncertainty_rf/uncertainty_ood_predictions.csv.gz",
            "composition_domain/composition_domain_assignments.csv.gz",
            "composition_domain/composition_domain_support.csv",
            "mixed_pb_sn_warning/mixed_pb_sn_warning_assignments.csv.gz",
            "mixed_pb_sn_warning/mixed_pb_sn_warning_comparisons.csv",
            "mixed_pb_sn_warning/mixed_pb_sn_warning_metrics.csv"]:
    need(paths.ARCH / rel, "archived output")
print("\nAll inputs present." if ok else "\nSome inputs are missing; see above.")
sys.exit(0 if ok else 1)
