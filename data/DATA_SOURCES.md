# Data sources and attribution

Both datasets were obtained from the UCI Machine Learning Repository under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

- Mansouri, K., Ringsted, T., Ballabio, D., Todeschini, R., & Consonni, V. (2013).
  QSAR biodegradation [Dataset]. https://doi.org/10.24432/C5H60M
  https://archive.ics.uci.edu/dataset/254/qsar+biodegradation
- Tüfekci, P. & Kaya, H. (2014). Combined Cycle Power Plant [Dataset].
  https://doi.org/10.24432/C5002N
  https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant

Changes: exact duplicate removal, removal of invalid CCPP relative humidity
values, fixed train/validation/test partition, addition of source_row_id for
lineage only. Only the four original development CSVs are included, with
unchanged ordering; no held-out predictor/target files or full raw archives.
The ID-only partition manifests preserve lineage. Original test results
are published aggregates; no test access is required to run the notebooks.

Original archive SHA256:
QSAR b5f7cf1b05564d94d65265a9a4aeae5fffcd15b8d3bcafe4225a8827d7ae08ac
CCPP cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a

This source registry replaces private storage links for portable export.
