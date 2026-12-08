# CENG 463 Machine Learning

QSAR classification and combined cycle power plant regression.

**Report:** [Report](report/CENG463%20report.pdf). The earlier LaTeX source is separately labeled; the exact final TeX was not supplied. The report links to this public repository and its audit access note.

## Reproduction

Open `notebooks/Classification.ipynb` or `notebooks/Regression.ipynb` in the extracted project. Default `REPLAY` reads and verifies published evidence; it does not fit models. Optional `TRAIN` with explicit confirmation runs independent development fits using original model factories and verified training/validation CSVs. `selected` retrains fixed finalists; `search` reruns initial and two refinement grids. Later adaptive MLP and LBFGS experiments are retained as historical code and results, not automatically repeated by the portable trainer. Original test sets are consumed. Only aggregate test results are included; no held-out inputs/targets or private checkpoints.

Dependencies: `notebooks/requirements-replay.txt`, `requirements.txt`, `ENVIRONMENT.md`. See `data/DATA_SOURCES.md` for UCI data attribution. New training outputs go to ignored `reproduction_runs/`. Full runtime verification of the new notebooks/trainer is pending.

## Provenance

`provenance/COMMIT_HISTORY.tsv` records 534 actual historical exam-related commits from private source snapshot `de8f6d2bfa980fe98c3bc5b1b7849d7123a07c1e`; no original Git objects or other course files are included. `provenance/RUN_LOG_INDEX.json` indexes 40 original logs with hashes and selected status markers. Full prompt and log records are provided separately for instructor review, not published by this exporter. The previous source archive and final PDF differ in version. Original source IDs are retained as provenance; final report links refer to this public repository.

Public repository: https://github.com/Coder-BerkayC/CENG463_BerkayCubukcuoglu_TakeHome
