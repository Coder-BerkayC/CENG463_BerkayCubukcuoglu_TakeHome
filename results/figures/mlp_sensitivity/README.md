# Sensitivity loss diagnostics

All 28 recipes use 280 original, checksummed inner monitor histories. No retraining. Loss is unpenalized predictive MSE (MW²), log scale. Solid lines average all ten folds; dashed lines average only surviving folds. Dots mark per-fold best epochs. Outer CV RMSE and train/CV gap are from separate refits. Asterisk: split/data diagnostics excluded from the original CV ranking.

## Overview

- [Loss atlas 1](loss_atlas_01.png) | [2](loss_atlas_02.png) | [3](loss_atlas_03.png)
- [CV ranking](sensitivity_cv_ranking.png) | [RMSE vs gap](sensitivity_gap_vs_rmse.png) | [Epoch distributions](sensitivity_epoch_distribution.png)
- [Reference ES_06](../model_diagnostics/ES_06_curve.png) | [Reference ES_12](../model_diagnostics/ES_12_curve.png)
- [Summary CSV](summary.csv)

## One-factor sensitivity (including reference controls)

- [Explicit L2 lambda](axis_explicit_L2.png)
- [Dropout probability](axis_dropout.png)
- [AdamW weight decay](axis_AdamW_weight_decay.png)
- [Training fraction](axis_available_training_data.png)
- [Outer / inner split seed](axis_split_seed_diagnostic.png)

## All 28 sensitivity recipes

| Recipe | Architecture | Method | Value | CV RMSE (MW) | Gap (MW) | Mean curve | Ten folds |
|---|---|---|---|---:|---:|---|---|
| SENS_19 | [96, 48] | AdamW weight decay | 0.001 | 3.8040 | 0.4117 | [PNG](SENS_19_curve.png) | [PNG](SENS_19_folds.png) |
| SENS_25 (diagnostic) | [96, 48] | Outer / inner split seed | 123/42 | 3.8126 | 0.4248 | [PNG](SENS_25_curve.png) | [PNG](SENS_25_folds.png) |
| SENS_01 | [96, 48] | Explicit L2 lambda | 1e-06 | 3.8205 | 0.3693 | [PNG](SENS_01_curve.png) | [PNG](SENS_01_folds.png) |
| SENS_02 | [96, 48] | Explicit L2 lambda | 1e-05 | 3.8397 | 0.2697 | [PNG](SENS_02_curve.png) | [PNG](SENS_02_folds.png) |
| SENS_26 (diagnostic) | [96, 48] | Outer / inner split seed | 42/123 | 3.8419 | 0.3899 | [PNG](SENS_26_curve.png) | [PNG](SENS_26_folds.png) |
| SENS_27 (diagnostic) | [64, 32] | Outer / inner split seed | 123/42 | 3.8471 | 0.2871 | [PNG](SENS_27_curve.png) | [PNG](SENS_27_folds.png) |
| SENS_17 | [96, 48] | AdamW weight decay | 1e-05 | 3.8479 | 0.4224 | [PNG](SENS_17_curve.png) | [PNG](SENS_17_folds.png) |
| SENS_18 | [96, 48] | AdamW weight decay | 0.0001 | 3.8656 | 0.3058 | [PNG](SENS_18_curve.png) | [PNG](SENS_18_folds.png) |
| SENS_20 | [96, 48] | AdamW weight decay | 0.01 | 3.8680 | 0.3043 | [PNG](SENS_20_curve.png) | [PNG](SENS_20_folds.png) |
| SENS_28 (diagnostic) | [64, 32] | Outer / inner split seed | 42/123 | 3.8723 | 0.3179 | [PNG](SENS_28_curve.png) | [PNG](SENS_28_folds.png) |
| SENS_10 | [96, 48] | Dropout probability | 0.1 | 3.8753 | 0.1624 | [PNG](SENS_10_curve.png) | [PNG](SENS_10_folds.png) |
| SENS_22 (diagnostic) | [96, 48] | Training fraction | 0.75 | 3.8841 | 0.3833 | [PNG](SENS_22_curve.png) | [PNG](SENS_22_folds.png) |
| SENS_09 | [96, 48] | Dropout probability | 0.05 | 3.8944 | 0.2352 | [PNG](SENS_09_curve.png) | [PNG](SENS_09_folds.png) |
| SENS_06 | [64, 32] | Explicit L2 lambda | 1e-05 | 3.8950 | 0.2208 | [PNG](SENS_06_curve.png) | [PNG](SENS_06_folds.png) |
| SENS_24 (diagnostic) | [64, 32] | Training fraction | 0.75 | 3.8987 | 0.3226 | [PNG](SENS_24_curve.png) | [PNG](SENS_24_folds.png) |
| SENS_13 | [64, 32] | Dropout probability | 0.05 | 3.9235 | 0.1959 | [PNG](SENS_13_curve.png) | [PNG](SENS_13_folds.png) |
| SENS_11 | [96, 48] | Dropout probability | 0.2 | 3.9245 | 0.1263 | [PNG](SENS_11_curve.png) | [PNG](SENS_11_folds.png) |
| SENS_14 | [64, 32] | Dropout probability | 0.1 | 3.9446 | 0.1653 | [PNG](SENS_14_curve.png) | [PNG](SENS_14_folds.png) |
| SENS_05 | [64, 32] | Explicit L2 lambda | 1e-06 | 3.9477 | 0.3195 | [PNG](SENS_05_curve.png) | [PNG](SENS_05_folds.png) |
| SENS_07 | [64, 32] | Explicit L2 lambda | 0.0001 | 3.9676 | 0.0648 | [PNG](SENS_07_curve.png) | [PNG](SENS_07_folds.png) |
| SENS_03 | [96, 48] | Explicit L2 lambda | 0.0001 | 3.9730 | 0.0911 | [PNG](SENS_03_curve.png) | [PNG](SENS_03_folds.png) |
| SENS_21 (diagnostic) | [96, 48] | Training fraction | 0.5 | 3.9941 | 0.3796 | [PNG](SENS_21_curve.png) | [PNG](SENS_21_folds.png) |
| SENS_15 | [64, 32] | Dropout probability | 0.2 | 4.0125 | 0.0889 | [PNG](SENS_15_curve.png) | [PNG](SENS_15_folds.png) |
| SENS_23 (diagnostic) | [64, 32] | Training fraction | 0.5 | 4.0153 | 0.3847 | [PNG](SENS_23_curve.png) | [PNG](SENS_23_folds.png) |
| SENS_12 | [96, 48] | Dropout probability | 0.3 | 4.0260 | 0.0975 | [PNG](SENS_12_curve.png) | [PNG](SENS_12_folds.png) |
| SENS_16 | [64, 32] | Dropout probability | 0.3 | 4.1123 | 0.0759 | [PNG](SENS_16_curve.png) | [PNG](SENS_16_folds.png) |
| SENS_08 | [64, 32] | Explicit L2 lambda | 0.001 | 4.1869 | 0.0064 | [PNG](SENS_08_curve.png) | [PNG](SENS_08_folds.png) |
| SENS_04 | [96, 48] | Explicit L2 lambda | 0.001 | 4.2003 | 0.0076 | [PNG](SENS_04_curve.png) | [PNG](SENS_04_folds.png) |
