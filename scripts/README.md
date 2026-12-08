# Execution entry points

`audit_data.py`: acquire official archives (or read existing `data/raw/qsar.zip` and `data/raw/ccpp.zip`), verify schema, generate structural audit JSON/CSV. No split, model, transformation fit or row removal. Executed successfully on both uploaded source archives in sandbox. Future entries: split generation, development experiments, frozen test and packaging.

`verify_audit_sources.py`: check ZIP CRC, compare five CCPP sheets as exact row multisets, count RH violations. Executed in sandbox. Run after audit_data.py; compare JSON results with committed evidence. No scientific interpretation.

`prepare_data.py`: verify source hashes, apply approved pre-split fixed exclusions, write ignored cleaned CSVs under data/prepared and publish aggregate treatment_summary.json. `source_row_id` is lineage metadata, not a predictor. No resampling or split. Pure cleaning function and two fixture tests checked in sandbox; integrated local CLI verified 2026-11-19.

`split_data.py`: after prepare_data.py, generate fixed 70/15/15 split with seed 42, QSAR stratified vs ordinary random aggregate comparison, CCPP random; tracked ID-only manifests, ignored train/validation CSVs and private test files, aggregate evidence. Refuse changed existing manifest. No model, CV execution or resampling. Local tests and execution verified on 2026-11-19; see results/split/split_summary.json.

`diagnose_gaussian_nb.py`: verifies QSAR training IDs against frozen manifest, computes classwise normality, constants and Pearson/Spearman associations, writes aggregate summary and detailed CSVs. Sandbox execution verified; local reproduction pending. No model fit.

`plan_robustness.py`: pure deterministic generator and validator for all 294 approved QSAR robustness scenarios; no source data, model training, corruption or scoring. Manifest fixed in configs/robustness_scenario_manifest.csv; actual execution pending.

`preflight_synthetic.py`: fail-closed configuration-only G1.14 entry point. Checks installed source config consistency before future model experiments; no training, no raw dataset and no test labels. Student workstation execution not yet verified.

run_g2_local_preflight.sh: guarded synthetic-only local test runner and single scoped Git evidence publisher. See internal/G2_LOCAL_PREFLIGHT_RUNBOOK.md. Student workstation execution pending; test/full-grid locked.
