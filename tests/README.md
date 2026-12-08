# Tests
Pending: training-fold-only preprocessing, invalid demonstration isolation, config validation, metric sanity checks and frozen-test gating. Add tests as code is implemented. Two audit fixture tests executed in assistant sandbox.

`test_audit_data.py`: two synthetic fixture checks for duplicate groups, class counts, anomaly flags and no mutation. Passed (2/2, 0.09 s); [log](../logs/audit_tests.txt). Student workstation reproduced successfully.

`test_prepare_data.py`: deterministic keep-first, inclusive RH bounds, overlap accounting, source IDs, no original mutation. 2/2 passed in sandbox (0.06s). Integrated CLI verified locally on 2026-11-19: all four tests passed in 0.47 s; [published run log](../logs/treatment_20261119_154752.txt).

`test_split_data.py`: planned allocation, reproducibility, disjointness/coverage, stratification, ordinary regression split. Three tests added; verified full suite 7/7 passing in 1.52 s in [local run](../logs/split_20261119_160508.txt).

`test_diagnose_gaussian_nb.py`: one synthetic classwise diagnostics test passed in sandbox (0.93 s); full local suite not rerun.

`test_plan_robustness.py`: fixture checks for 294 full factorial scenarios, group counts and all 2352 unique model-scenario pairs; not yet executed.

`test_implementation_synthetic.py`: nine synthetic fixture tests for config counts, test lock, canonical fit keys, cap, failure stop and two-thread duplicate protection. Assistant sandbox: 9 passed in 0.08 s, see [evidence](../logs/g114_synthetic_tests_20261123.md). Tests have not yet been run in the user's full local repository.
