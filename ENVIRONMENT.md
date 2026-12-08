# Recorded original environment

Final QSAR run (2026-12-08): Python 3.12.15, PyTorch 2.10.0+cpu,
NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.9.1. CPU-only; model
training and timing used controlled thread limits (4 where configured).
Original exact additional package versions/hardware identifiers were not
fully captured in this final log. 149 software tests passed, 20 warnings:
Optuna BruteForceSampler experimental API and sklearn GradientBoosting
criterion deprecation. The full dependency list in requirements.txt
is provisional, not a fully validated lockfile. Pin observed versions
in an environment compatible with the original Python and CPU Torch build.
New reproduction runs record their actual versions separately.
