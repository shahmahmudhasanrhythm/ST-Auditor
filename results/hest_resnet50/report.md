# HEST-Benchmark

Protocol: **leave-one-task-out**

### Per held-out task (95% CI, resampling genes)

| held-out task | auditor AUROC | predicted level AUROC | auditor − predicted level, AUROC | auditor − predicted level, AURC gain | best other baseline | auditor − it, AUROC |
|---|---|---|---|---|---|---|
| CCRCC | 0.668 | 0.665 | +0.004 [-0.002, +0.010] | +0.034 [+0.017, +0.051] | abs_pred_z (0.657) | +0.012 [-0.004, +0.029] |
| COAD | 0.658 | 0.591 | +0.067 [+0.042, +0.088] ✅ | +0.178 [+0.127, +0.220] | knn_distance (0.663) | -0.005 [-0.049, +0.047] |
| HCC | 0.532 | 0.527 | +0.005 [-0.021, +0.032] | +0.011 [-0.038, +0.058] | knn_distance (0.592) | -0.060 [-0.112, -0.010] |
| IDC | 0.592 | 0.552 | +0.040 [+0.020, +0.062] ✅ | +0.076 [+0.031, +0.122] | disagreement (0.554) | +0.038 [+0.003, +0.077] |
| LUNG | 0.626 | 0.573 | +0.053 [+0.025, +0.083] ✅ | +0.087 [+0.049, +0.126] | disagreement (0.537) | +0.089 [+0.054, +0.127] |
| LYMPH_IDC | 0.701 | 0.645 | +0.055 [+0.012, +0.101] ✅ | +0.039 [-0.034, +0.107] | neighbour_residual (0.563) | +0.138 [+0.089, +0.187] |
| PAAD | 0.627 | 0.651 | -0.025 [-0.045, -0.007] | -0.021 [-0.051, +0.007] | neighbour_residual (0.581) | +0.046 [+0.023, +0.068] |
| PRAD | 0.721 | 0.693 | +0.028 [+0.020, +0.037] ✅ | +0.143 [+0.130, +0.159] | abs_pred_z (0.667) | +0.054 [+0.033, +0.075] |
| READ | 0.744 | 0.735 | +0.009 [-0.005, +0.024] | +0.013 [-0.005, +0.032] | abs_pred_z (0.662) | +0.082 [+0.033, +0.134] |
| SKCM | 0.752 | 0.728 | +0.024 [+0.006, +0.045] ✅ | +0.087 [+0.058, +0.120] | abs_pred_z (0.678) | +0.074 [+0.047, +0.101] |

**The auditor beats predicted level (95% CI above 0) on 6 of 10 held-out tasks.** All tasks pooled: AUROC +0.026 [+0.018, +0.034], AURC gain +0.065 [+0.050, +0.078].

### Trust-score quality (mean over tasks)

| score | within-gene AUROC | within-gene Spearman | AURC gain | error kept / all (top 50%) |
|---|---|---|---|---|
| auditor | 0.662 | 0.349 | 0.372 | 0.786 |
| predicted_level | 0.636 | 0.339 | 0.307 | 0.815 |
| abs_pred_z | 0.578 | 0.004 | 0.018 | 0.993 |
| neighbour_residual | 0.571 | 0.164 | 0.163 | 0.914 |
| disagreement | 0.562 | 0.102 | 0.107 | 0.938 |
| roughness | 0.552 | 0.062 | 0.069 | 0.956 |
| knn_distance | 0.551 | 0.082 | 0.135 | 0.943 |
| random | 0.500 | -0.000 | -0.001 | 1.000 |
| gene_difficulty | 0.460 | -0.056 | -0.096 | 1.051 |

### Routing (per task)

**CCRCC** (67396 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.193 | 0.580 |
| ridge_context | 0.223 | 0.582 |
| knn | 0.128 | 0.600 |
| mlp | 0.171 | 0.582 |
| mean_ensemble | 0.202 | 0.571 |
| auditor_router | 0.188 | 0.554 |
| oracle_router | 0.585 | 0.405 |

**COAD** (14572 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.039 | 1.051 |
| ridge_context | 0.065 | 1.074 |
| knn | 0.049 | 1.021 |
| mlp | 0.014 | 1.100 |
| mean_ensemble | 0.046 | 1.028 |
| auditor_router | 0.036 | 1.035 |
| oracle_router | 0.435 | 0.768 |

**HCC** (4196 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | -0.141 | 0.527 |
| ridge_context | -0.139 | 0.550 |
| knn | -0.153 | 0.534 |
| mlp | -0.110 | 0.586 |
| mean_ensemble | -0.144 | 0.535 |
| auditor_router | -0.134 | 0.503 |
| oracle_router | 0.340 | 0.398 |

**IDC** (15005 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.298 | 1.148 |
| ridge_context | 0.285 | 1.174 |
| knn | 0.244 | 1.178 |
| mlp | 0.295 | 1.138 |
| mean_ensemble | 0.305 | 1.126 |
| auditor_router | 0.286 | 1.143 |
| oracle_router | 0.599 | 0.807 |

**LUNG** (5206 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.296 | 0.977 |
| ridge_context | 0.292 | 0.977 |
| knn | 0.277 | 0.996 |
| mlp | 0.249 | 1.027 |
| mean_ensemble | 0.296 | 0.970 |
| auditor_router | 0.283 | 0.980 |
| oracle_router | 0.527 | 0.728 |

**LYMPH_IDC** (16000 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | -0.027 | 0.596 |
| ridge_context | -0.020 | 0.604 |
| knn | -0.040 | 0.626 |
| mlp | -0.027 | 0.595 |
| mean_ensemble | -0.032 | 0.593 |
| auditor_router | -0.021 | 0.545 |
| oracle_router | 0.286 | 0.452 |

**PAAD** (7571 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.298 | 0.817 |
| ridge_context | 0.313 | 0.816 |
| knn | 0.255 | 0.825 |
| mlp | 0.307 | 0.823 |
| mean_ensemble | 0.324 | 0.796 |
| auditor_router | 0.283 | 0.811 |
| oracle_router | 0.643 | 0.563 |

**PRAD** (62557 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.284 | 0.560 |
| ridge_context | 0.264 | 0.606 |
| knn | 0.263 | 0.539 |
| mlp | 0.266 | 0.562 |
| mean_ensemble | 0.306 | 0.538 |
| auditor_router | 0.276 | 0.540 |
| oracle_router | 0.659 | 0.364 |

**READ** (8407 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | -0.033 | 0.496 |
| ridge_context | 0.021 | 0.555 |
| knn | -0.040 | 0.490 |
| mlp | 0.001 | 0.526 |
| mean_ensemble | -0.020 | 0.506 |
| auditor_router | -0.009 | 0.439 |
| oracle_router | 0.457 | 0.351 |

**SKCM** (3034 spots, 50 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.393 | 1.128 |
| ridge_context | 0.440 | 1.195 |
| knn | 0.236 | 1.195 |
| mlp | 0.347 | 1.244 |
| mean_ensemble | 0.404 | 1.116 |
| auditor_router | 0.342 | 1.062 |
| oracle_router | 0.726 | 0.696 |







_Run time: 2057 s, seed 0._
