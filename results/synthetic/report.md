# Synthetic organs

Protocol: **leave-one-task-out**

### Per held-out task (95% CI, resampling genes)

| held-out task | auditor AUROC | predicted level | auditor − predicted level | auditor − smoothed predicted level | best other baseline | auditor − it |
|---|---|---|---|---|---|---|
| organ0 | 0.605 | 0.508 | +0.096 [+0.064, +0.126] ✅ | +0.099 [+0.069, +0.127] ✅ | neighbour_residual (0.558) | +0.046 [+0.033, +0.059] |
| organ1 | 0.606 | 0.519 | +0.087 [+0.064, +0.109] ✅ | +0.085 [+0.064, +0.105] ✅ | neighbour_residual (0.554) | +0.052 [+0.042, +0.062] |
| organ2 | 0.591 | 0.489 | +0.102 [+0.072, +0.132] ✅ | +0.101 [+0.071, +0.130] ✅ | neighbour_residual (0.551) | +0.040 [+0.033, +0.048] |
| organ3 | 0.594 | 0.496 | +0.097 [+0.067, +0.128] ✅ | +0.093 [+0.065, +0.122] ✅ | neighbour_residual (0.545) | +0.049 [+0.035, +0.064] |
| organ4 | 0.603 | 0.518 | +0.085 [+0.057, +0.113] ✅ | +0.085 [+0.058, +0.112] ✅ | disagreement (0.556) | +0.048 [+0.029, +0.066] |

All differences are within-gene AUROC.

**Beats predicted level on 5 of 5 held-out tasks; beats the smoothed version on 5 of 5.** Pooled over all tasks: vs predicted level +0.093 [+0.080, +0.107], vs smoothed +0.093 [+0.080, +0.105] (AUROC); AURC gain vs predicted level +0.219 [+0.198, +0.241].

### Ablation: what each upgrade adds

Same audit tables, same protocol, only the auditor changes.

| auditor version                        |   within-gene AUROC |   AURC gain |   error kept / all (top 50%) | vs smoothed bar, pooled AUROC   | wins vs smoothed bar   |
|:---------------------------------------|--------------------:|------------:|-----------------------------:|:--------------------------------|:-----------------------|
| v0.1 (log error)                       |               0.593 |       0.175 |                        0.898 | +0.086 [+0.072, +0.100]         | 5 / 5                  |
| + smoothed target                      |               0.596 |       0.175 |                        0.901 | +0.089 [+0.076, +0.102]         | 5 / 5                  |
| + rank target                          |               0.599 |       0.185 |                        0.892 | +0.092 [+0.078, +0.106]         | 5 / 5                  |
| smoothed + rank                        |               0.604 |       0.185 |                        0.895 | +0.097 [+0.084, +0.109]         | 5 / 5                  |
| smoothed + rank + smooth map (default) |               0.600 |       0.180 |                        0.899 | +0.093 [+0.080, +0.105]         | 5 / 5                  |

### Trust-score quality (mean over tasks)

| score | within-gene AUROC | within-gene Spearman | AURC gain | error kept / all (top 50%) |
|---|---|---|---|---|
| auditor | 0.600 | 0.150 | 0.180 | 0.899 |
| neighbour_residual | 0.550 | 0.076 | 0.091 | 0.947 |
| disagreement | 0.543 | 0.062 | 0.067 | 0.957 |
| roughness | 0.526 | 0.035 | 0.039 | 0.974 |
| abs_pred_z | 0.516 | 0.019 | 0.023 | 0.983 |
| predicted_level_smooth | 0.507 | -0.009 | -0.017 | 1.001 |
| predicted_level | 0.506 | -0.016 | -0.040 | 1.004 |
| knn_distance | 0.505 | 0.008 | 0.016 | 0.993 |
| random | 0.500 | 0.000 | 0.000 | 1.000 |
| gene_difficulty | 0.483 | -0.024 | -0.031 | 1.018 |

### Routing (per task)

Pearson is computed the official HEST-Benchmark way: per gene within each held-out patient fold, then averaged.

**organ0** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.393 | 0.513 |
| ridge_context | 0.351 | 0.556 |
| knn | 0.305 | 0.550 |
| mlp | 0.344 | 0.538 |
| mean_ensemble | 0.382 | 0.515 |
| auditor_router | 0.369 | 0.516 |
| auditor_weighted | 0.386 | 0.509 |
| oracle_router | 0.731 | 0.351 |

**organ1** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.474 | 0.480 |
| ridge_context | 0.437 | 0.525 |
| knn | 0.407 | 0.505 |
| mlp | 0.449 | 0.496 |
| mean_ensemble | 0.484 | 0.473 |
| auditor_router | 0.476 | 0.472 |
| auditor_weighted | 0.491 | 0.466 |
| oracle_router | 0.770 | 0.309 |

**organ2** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.439 | 0.460 |
| ridge_context | 0.429 | 0.481 |
| knn | 0.370 | 0.484 |
| mlp | 0.417 | 0.478 |
| mean_ensemble | 0.454 | 0.454 |
| auditor_router | 0.441 | 0.457 |
| auditor_weighted | 0.458 | 0.451 |
| oracle_router | 0.745 | 0.307 |

**organ3** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.450 | 0.499 |
| ridge_context | 0.419 | 0.552 |
| knn | 0.377 | 0.529 |
| mlp | 0.445 | 0.519 |
| mean_ensemble | 0.455 | 0.498 |
| auditor_router | 0.442 | 0.495 |
| auditor_weighted | 0.460 | 0.491 |
| oracle_router | 0.755 | 0.335 |

**organ4** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.358 | 0.567 |
| ridge_context | 0.340 | 0.657 |
| knn | 0.333 | 0.566 |
| mlp | 0.365 | 0.559 |
| mean_ensemble | 0.394 | 0.548 |
| auditor_router | 0.370 | 0.545 |
| auditor_weighted | 0.398 | 0.536 |
| oracle_router | 0.764 | 0.340 |



![AUROC](auroc.png)

![Risk-coverage](risk_coverage.png)

_Run time: 366 s, seed 0._

### Did it find the planted failures? (held-out organ 'organ0')

Hidden and conditional genes should look worse than visible genes, and conditional genes should look worst in tumour and immune regions.

|                             |   real error |   auditor's estimate (rank 0-1) |
|:----------------------------|-------------:|---------------------:|
| ('conditional', 'immune')   |        0.866 |                0.537 |
| ('conditional', 'necrosis') |        0.605 |                0.5   |
| ('conditional', 'stroma')   |        0.501 |                0.391 |
| ('conditional', 'tumour')   |        0.978 |                0.535 |
| ('hidden', 'immune')        |        0.892 |                0.525 |
| ('hidden', 'necrosis')      |        0.763 |                0.502 |
| ('hidden', 'stroma')        |        0.676 |                0.446 |
| ('hidden', 'tumour')        |        0.939 |                0.522 |
| ('visible', 'immune')       |        0.685 |                0.498 |
| ('visible', 'necrosis')     |        0.715 |                0.529 |
| ('visible', 'stroma')       |        0.693 |                0.488 |
| ('visible', 'tumour')       |        0.683 |                0.51  |

Cheating ceiling (knows true regions): within-gene AUROC 0.603. Errors at single spots are dominated by counting noise, so no auditor can get close to 1.0 here.
