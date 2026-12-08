# MLP loss diagnostics

All curves are from the 290 completed inner monitoring fits, with no retraining. Outer CV scores are from separate full outer-training refits. Solid means include all ten folds; dashed means use only folds still observed (changing composition). Dots mark individual best epochs. MSE is in MW², logarithmic axis. Historical fixed-epoch records have no epoch-level validation history.

## Overview

- [All families train/CV comparison](all_families_cv.png)
- [MLP CV ranking](mlp_cv_ranking.png)
- [MLP gap versus CV RMSE](mlp_gap_vs_rmse.png)
- [Epoch distributions](mlp_epoch_distribution.png)
- [Atlas page 1](loss_atlas_01.png) | [page 2](loss_atlas_02.png) | [page 3](loss_atlas_03.png)
- [Numerical summary CSV](summary.csv)

## Individual models (sorted by outer CV RMSE)

| Recipe | Architecture | CV RMSE (MW) | Gap (MW) | Median best epoch | Mean loss curve | 10 fold curves |
|---|---|---:|---:|---:|---|---|
| ES_06 | [96, 48] | 3.8148 | 0.3689 | 155.5 | [PNG](ES_06_curve.png) | [PNG](ES_06_folds.png) |
| ES_07 | [128, 64] | 3.8385 | 0.4673 | 158 | [PNG](ES_07_curve.png) | [PNG](ES_07_folds.png) |
| ES_05 | [64, 64] | 3.8498 | 0.4138 | 155.5 | [PNG](ES_05_curve.png) | [PNG](ES_05_folds.png) |
| ES_17 | [64, 32] | 3.8512 | 0.3044 | 106 | [PNG](ES_17_curve.png) | [PNG](ES_17_folds.png) |
| ES_21 | [48, 48] | 3.8531 | 0.3097 | 160.5 | [PNG](ES_21_curve.png) | [PNG](ES_21_folds.png) |
| ES_15 | [64, 32] | 3.8596 | 0.2734 | 203.5 | [PNG](ES_15_curve.png) | [PNG](ES_15_folds.png) |
| ES_08 | [64, 32] | 3.8600 | 0.3278 | 170 | [PNG](ES_08_curve.png) | [PNG](ES_08_folds.png) |
| ES_18 | [64, 32] | 3.8682 | 0.2724 | 274.5 | [PNG](ES_18_curve.png) | [PNG](ES_18_folds.png) |
| ES_09 | [64, 32] | 3.8756 | 0.3080 | 162.5 | [PNG](ES_09_curve.png) | [PNG](ES_09_folds.png) |
| ES_13 | [64, 32] | 3.8771 | 0.2045 | 312 | [PNG](ES_13_curve.png) | [PNG](ES_13_folds.png) |
| ES_11 | [64, 32] | 3.8791 | 0.2719 | 175 | [PNG](ES_11_curve.png) | [PNG](ES_11_folds.png) |
| ES_19 | [48, 24] | 3.8948 | 0.2437 | 176.5 | [PNG](ES_19_curve.png) | [PNG](ES_19_folds.png) |
| ES_22 | [32, 64] | 3.8951 | 0.3198 | 153 | [PNG](ES_22_curve.png) | [PNG](ES_22_folds.png) |
| ES_03 | [48, 24] | 3.8958 | 0.2389 | 169 | [PNG](ES_03_curve.png) | [PNG](ES_03_folds.png) |
| ES_14 | [64, 32] | 3.8958 | 0.2676 | 202 | [PNG](ES_14_curve.png) | [PNG](ES_14_folds.png) |
| ES_12 | [64, 32] | 3.9099 | 0.3040 | 157.5 | [PNG](ES_12_curve.png) | [PNG](ES_12_folds.png) |
| ES_10 | [64, 32] | 3.9182 | 0.2960 | 134 | [PNG](ES_10_curve.png) | [PNG](ES_10_folds.png) |
| ES_25 | [16, 32, 48] | 3.9186 | 0.3870 | 156.5 | [PNG](ES_25_curve.png) | [PNG](ES_25_folds.png) |
| ES_24 | [48, 32, 16] | 3.9207 | 0.2726 | 108.5 | [PNG](ES_24_curve.png) | [PNG](ES_24_folds.png) |
| ES_16 | [64, 32] | 3.9208 | 0.3143 | 144 | [PNG](ES_16_curve.png) | [PNG](ES_16_folds.png) |
| ES_29 | [32, 16] | 3.9260 | 0.1871 | 267 | [PNG](ES_29_curve.png) | [PNG](ES_29_folds.png) |
| ES_04 | [64, 16] | 3.9264 | 0.2487 | 161 | [PNG](ES_04_curve.png) | [PNG](ES_04_folds.png) |
| ES_02 | [32, 32] | 3.9318 | 0.2014 | 132 | [PNG](ES_02_curve.png) | [PNG](ES_02_folds.png) |
| ES_23 | [32, 32, 32] | 3.9451 | 0.3984 | 132.5 | [PNG](ES_23_curve.png) | [PNG](ES_23_folds.png) |
| ES_27 | [16, 16, 16, 16, 16, 16] | 3.9707 | 0.2661 | 119 | [PNG](ES_27_curve.png) | [PNG](ES_27_folds.png) |
| ES_26 | [24, 24, 24, 24] | 3.9777 | 0.3433 | 99.5 | [PNG](ES_26_curve.png) | [PNG](ES_26_folds.png) |
| ES_20 | [96] | 3.9996 | 0.1233 | 122.5 | [PNG](ES_20_curve.png) | [PNG](ES_20_folds.png) |
| ES_01 | [16, 8] | 4.0212 | 0.0762 | 143 | [PNG](ES_01_curve.png) | [PNG](ES_01_folds.png) |
| ES_28 | [16] | 4.0546 | 0.0410 | 181 | [PNG](ES_28_curve.png) | [PNG](ES_28_folds.png) |
