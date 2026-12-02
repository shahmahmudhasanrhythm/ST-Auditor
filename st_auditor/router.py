"""Use the auditor to pick, for every spot and gene, the predictor to believe.

Different models fail in different places (retrieval breaks on unusual tissue,
linear models miss non-linear genes...). If the auditor knows where each one
fails, then "for each spot and gene, use the model the auditor trusts most"
can beat every single model. We compare against:

    each predictor alone
    mean_ensemble   average of all predictors (a strong, standard baseline)
    oracle_router   cheats by looking at the truth: the best possible routing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .crossfit import AuditTable


def _cube(table: AuditTable, values: np.ndarray) -> np.ndarray:
    """Reshape a per-row vector into (n_spots, n_genes, n_predictors)."""
    n, g = table.Y.shape
    names = table.predictor_names
    cube = np.full((n, g, len(names)), np.nan, dtype=np.float32)
    p = table.rows["predictor"].astype(str).map({nm: i for i, nm in enumerate(names)}).to_numpy()
    cube[table.rows["spot"].to_numpy(), table.rows["gene"].to_numpy(), p] = values
    return cube


def _per_gene(pred: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    rs = [np.corrcoef(pred[:, j], Y[:, j])[0, 1] for j in range(Y.shape[1])
          if np.ptp(Y[:, j]) > 0 and np.ptp(pred[:, j]) > 0]
    return float(np.mean(rs)), float(np.mean(np.abs(pred - Y)))


def route(table: AuditTable, score: np.ndarray) -> pd.DataFrame:
    Y = table.Y
    preds = np.stack([table.preds[nm] for nm in table.predictor_names], axis=-1)  # (n, g, p)
    out = []
    for i, nm in enumerate(table.predictor_names):
        out.append((nm, *_per_gene(preds[..., i], Y)))
    out.append(("mean_ensemble", *_per_gene(preds.mean(-1), Y)))

    choice = np.nanargmin(_cube(table, score), axis=-1)
    routed = np.take_along_axis(preds, choice[..., None], -1)[..., 0]
    out.append(("auditor_router", *_per_gene(routed, Y)))

    best = np.abs(preds - Y[..., None]).argmin(-1)
    oracle = np.take_along_axis(preds, best[..., None], -1)[..., 0]
    out.append(("oracle_router", *_per_gene(oracle, Y)))
    return pd.DataFrame(out, columns=["method", "mean_pearson", "mae"])
