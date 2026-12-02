# Synthetic organs

Protocol: **leave-one-task-out**

### Trust-score quality (mean over tasks)

| score | within-gene AUROC | within-gene Spearman | AURC gain | error kept / all (top 50%) |
|---|---|---|---|---|
| auditor | 0.593 | 0.154 | 0.175 | 0.898 |
| neighbour_residual | 0.550 | 0.076 | 0.091 | 0.947 |
| disagreement | 0.543 | 0.062 | 0.067 | 0.957 |
| roughness | 0.526 | 0.035 | 0.039 | 0.974 |
| abs_pred_z | 0.516 | 0.019 | 0.023 | 0.983 |
| predicted_level | 0.506 | -0.016 | -0.040 | 1.004 |
| knn_distance | 0.505 | 0.008 | 0.016 | 0.993 |
| random | 0.500 | 0.000 | 0.000 | 1.000 |
| gene_difficulty | 0.483 | -0.024 | -0.031 | 1.018 |

### Routing (per task)

**organ0** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.371 | 0.513 |
| ridge_context | 0.318 | 0.556 |
| knn | 0.299 | 0.550 |
| mlp | 0.345 | 0.538 |
| mean_ensemble | 0.364 | 0.515 |
| auditor_router | 0.357 | 0.514 |
| oracle_router | 0.715 | 0.351 |

**organ1** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.468 | 0.480 |
| ridge_context | 0.410 | 0.525 |
| knn | 0.403 | 0.505 |
| mlp | 0.449 | 0.496 |
| mean_ensemble | 0.476 | 0.473 |
| auditor_router | 0.465 | 0.471 |
| oracle_router | 0.764 | 0.309 |

**organ2** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.428 | 0.460 |
| ridge_context | 0.404 | 0.481 |
| knn | 0.364 | 0.484 |
| mlp | 0.402 | 0.478 |
| mean_ensemble | 0.442 | 0.454 |
| auditor_router | 0.416 | 0.460 |
| oracle_router | 0.738 | 0.307 |

**organ3** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.431 | 0.499 |
| ridge_context | 0.382 | 0.552 |
| knn | 0.373 | 0.529 |
| mlp | 0.434 | 0.519 |
| mean_ensemble | 0.434 | 0.498 |
| auditor_router | 0.430 | 0.496 |
| oracle_router | 0.744 | 0.335 |

**organ4** (4608 spots, 40 genes)

| method | mean per-gene Pearson | MAE |
|---|---|---|
| ridge | 0.328 | 0.567 |
| ridge_context | 0.272 | 0.657 |
| knn | 0.334 | 0.566 |
| mlp | 0.367 | 0.559 |
| mean_ensemble | 0.364 | 0.548 |
| auditor_router | 0.347 | 0.542 |
| oracle_router | 0.753 | 0.340 |



![AUROC](auroc.png)

![Risk-coverage](risk_coverage.png)

_Run time: 99 s, seed 0._

### Did it find the planted failures? (held-out organ 'organ0')

Hidden and conditional genes should look worse than visible genes, and conditional genes should look worst in tumour and immune regions.

|                             |   real error |   auditor's estimate |
|:----------------------------|-------------:|---------------------:|
| ('conditional', 'immune')   |        0.866 |                0.748 |
| ('conditional', 'necrosis') |        0.605 |                0.647 |
| ('conditional', 'stroma')   |        0.501 |                0.525 |
| ('conditional', 'tumour')   |        0.978 |                0.718 |
| ('hidden', 'immune')        |        0.892 |                0.785 |
| ('hidden', 'necrosis')      |        0.763 |                0.712 |
| ('hidden', 'stroma')        |        0.676 |                0.651 |
| ('hidden', 'tumour')        |        0.939 |                0.768 |
| ('visible', 'immune')       |        0.685 |                0.637 |
| ('visible', 'necrosis')     |        0.715 |                0.641 |
| ('visible', 'stroma')       |        0.693 |                0.605 |
| ('visible', 'tumour')       |        0.683 |                0.634 |

Cheating ceiling (knows true regions): within-gene AUROC 0.603. Errors at single spots are dominated by counting noise, so no auditor can get close to 1.0 here.
