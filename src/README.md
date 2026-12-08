# Source code
Reserved for reusable Python functions organized by question and common pipeline/evaluation helpers. No implementation yet. Use relative paths and student-approved configurations. Keep valid experiments separate from deliberately invalid Q1 leakage demonstration.

`experiment_control.py`: G1.14 approved-config preflight. Reads JSON only, recomputes candidate x scaler x fold counts and rejects mismatched 8240 CV fits, budget/cap drift, unapproved full grid or test access. Does NOT read dataset rows or train estimators.

`fit_ledger.py`: Linux `fcntl` file-lock + atomic JSON replacement for SHA256-keyed candidate/fold attempt reservations. Duplicate/completed fit guards, hard attempt cap and stop-on-failure. Do not equate synthetic ledger tests with actual model fits. Custom PyTorch wrapper is a separate pending phase.


### 2026-11-24 | New G2 module
- torch_mlp_adapter.py: student-approved sklearn-compatible CPU-only float64 PyTorch MLPRegressor; external feature scaling required; fit-local y standardization; AdamW/LBFGS. Synthetic tests: ../tests/test_torch_mlp_adapter.py. Check log ../logs/g2_synthetic_adapter_optuna_20261124.md.
- This component is not a real-data runner; approved fit ledger and final test lock still govern experiments.
