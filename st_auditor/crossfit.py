"""Turn a task into an *audit table*: one row per (spot, gene, predictor).

The single most important idea here is **cross-fitting** (out-of-fold
prediction). To teach an auditor what a model's mistakes look like, we need
mistakes the model made on patients it never trained on. So:

    split patients into K folds
    for each fold k:
        train every predictor on the other folds
        predict fold k  ->  honest, out-of-fold errors
        describe each prediction using ONLY the other folds' data

Every row then carries:

    target    err = |truth - prediction| / gene_std     (what the auditor predicts)
    describes the prediction, the spot and the gene    (what the auditor sees)

Nothing in a row's description is computed from that row's own truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .data import STTask
from .predictors import make_predictor

# Columns the auditor is allowed to use as inputs (besides image PCs and the
# predictor's identity, which the Auditor adds itself).
DESCRIPTORS = [
    "pred_z",      # prediction, in units of the gene's spread (z-score)
    "abs_pred_z",  # how far from the gene's average the prediction is
    "disagree",    # how much the different predictors disagree here
    "roughness",   # prediction minus its spatial neighbours' predictions
    "g_mean", "g_std", "g_zero",  # gene: average level, spread, fraction of zeros
    "g_r2",        # gene: how predictable it was in inner cross-validation
    "g_autocorr",  # gene: how spatially smooth it is
    "nbr_resid",   # spot x gene: how wrong a model was on the most similar-looking
                   #   training tiles, for this gene (local difficulty)
    "knn_dist",    # spot: how unlike the training tiles this tile is (out-of-distribution)
    "hetero",      # spot: how different this tile is from its neighbours
]


@dataclass
class AuditTable:
    task: str
    genes: list[str]
    predictor_names: list[str]
    rows: pd.DataFrame
    spot_X: np.ndarray            # image features, for the auditor's image PCs
    Y: np.ndarray                 # truth, (n_spots, n_genes) - for evaluation only
    preds: dict[str, np.ndarray]  # out-of-fold predictions per predictor
    spot_fold: np.ndarray
    meta: dict = field(default_factory=dict)
    nbr: np.ndarray | None = None  # (n_spots, k) spatial neighbours on the same slide


def smooth_over_neighbours(table: "AuditTable", values: np.ndarray, k: int = 6) -> np.ndarray:
    """Average a per-row value with the same gene & predictor at the k neighbouring spots.

    Neighbours are on the same slide, so they are in the same fold: no information
    crosses between training and test patients.
    """
    if table.nbr is None or k <= 0:
        return np.asarray(values, dtype=np.float32)
    rows = table.rows
    n, g = table.Y.shape
    pid = rows["predictor"].astype(str).map({nm: i for i, nm in enumerate(table.predictor_names)}).to_numpy()
    spot, gene = rows["spot"].to_numpy(), rows["gene"].to_numpy()
    cube = np.full((n, g, len(table.predictor_names)), np.nan, dtype=np.float32)
    cube[spot, gene, pid] = values
    nb = table.nbr[:, :k]
    total = np.nan_to_num(cube).copy()
    count = np.isfinite(cube).astype(np.float32)
    for j in range(nb.shape[1]):
        c = cube[nb[:, j]]
        total += np.nan_to_num(c)
        count += np.isfinite(c)
    return (total / np.maximum(count, 1))[spot, gene, pid]


def _inner_oof(X, ctx, Y, groups, seed):
    """Inner, patient-level cross-validated ridge predictions on the training fold.

    Returns (per-gene R^2, out-of-fold predictions). Used to describe how hard
    each gene is, and how wrong a model tends to be on each training tile.
    """
    ug = np.unique(groups)
    if len(ug) < 2:
        return np.zeros(Y.shape[1]), np.tile(Y.mean(0), (len(Y), 1))
    oof = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=min(3, len(ug))).split(X, Y, groups):
        oof[te] = make_predictor("ridge", seed).fit(X[tr], ctx[tr], Y[tr]).predict(X[te], ctx[te])
    sse = ((Y - oof) ** 2).sum(0)
    sst = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-9
    return 1 - sse / sst, oof


def _spatial_autocorr(Y, nb):
    """Per-gene correlation between each spot and the mean of its neighbours."""
    a = Y - Y.mean(0)
    b = nb - nb.mean(0)
    return (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-9)


def build_audit_table(
    task: STTask,
    predictor_names=("ridge", "ridge_context", "knn", "mlp"),
    n_folds: int = 5,
    k_spatial: int = 6,
    seed: int = 0,
    external_preds: dict[str, np.ndarray] | None = None,
    verbose: bool = False,
) -> AuditTable:
    """Cross-fit predictors on `task` and describe every out-of-fold prediction.

    external_preds: optional {name: (n_spots, n_genes)} out-of-fold predictions
    from models trained elsewhere (they must also be patient-level out-of-fold).
    """
    names = list(predictor_names) + list((external_preds or {}).keys())
    n, g = task.n_spots, task.n_genes
    nbr = task.spatial_neighbors(k_spatial)
    ctx = task.X[nbr].mean(1)

    n_pat = len(task.patients)
    if n_pat < 2:
        raise ValueError(f"{task.name}: need at least 2 patients for patient-level folds")
    spot_fold = np.full(n, -1, dtype=np.int16)
    preds = {nm: np.full((n, g), np.nan, dtype=np.float32) for nm in names}
    chunks = []

    folds = GroupKFold(n_splits=min(n_folds, n_pat)).split(task.X, task.Y, task.patient)
    for k, (tr, te) in enumerate(folds):
        spot_fold[te] = k
        if verbose:
            print(f"  [{task.name}] fold {k}: train {len(tr)} spots, test {len(te)} spots")
        Ytr = task.Y[tr]

        # --- gene descriptors (training fold only) ---
        g_mean = Ytr.mean(0)
        g_std = Ytr.std(0) + 1e-3
        g_zero = (Ytr <= 1e-6).mean(0)
        g_r2, inner_oof = _inner_oof(task.X[tr], ctx[tr], Ytr, task.patient[tr], seed)
        resid_tr = np.abs(Ytr - inner_oof) / g_std
        # neighbours of training spots are on the same slide, so also training spots
        g_auto = _spatial_autocorr(Ytr, task.Y[nbr[tr]].mean(1))

        # --- spot descriptors ---
        sc = StandardScaler().fit(task.X[tr])
        Xs = sc.transform(task.X)
        pca = PCA(n_components=min(32, Xs.shape[1], len(tr) - 1), random_state=seed).fit(Xs[tr])
        Ztr, Zte = pca.transform(Xs[tr]), pca.transform(Xs[te])
        nn = NearestNeighbors(n_neighbors=min(10, len(tr))).fit(Ztr)
        d_te, i_te = nn.kneighbors(Zte)
        d_te = d_te.mean(1)
        nbr_resid = resid_tr[i_te].mean(1)          # (n_te, g)
        rng = np.random.default_rng(seed + k)
        sub = rng.choice(len(tr), size=min(3000, len(tr)), replace=False)
        nn_self = NearestNeighbors(n_neighbors=min(11, len(tr))).fit(Ztr)
        d_tr = nn_self.kneighbors(Ztr[sub])[0][:, 1:].mean(1)
        knn_dist = d_te / (np.median(d_tr) + 1e-9)
        het_all = np.linalg.norm(Xs - sc.transform(ctx), axis=1)
        hetero = het_all[te] / (np.median(het_all[tr]) + 1e-9)

        # --- predictions ---
        P = {}
        for nm in predictor_names:
            P[nm] = make_predictor(nm, seed).fit(task.X[tr], ctx[tr], Ytr).predict(task.X[te], ctx[te])
        for nm, arr in (external_preds or {}).items():
            P[nm] = np.asarray(arr, dtype=np.float32)[te]
        stack = np.stack([P[nm] for nm in names])           # (n_pred, n_te, g)
        disagree = stack.std(0) / g_std

        for nm in names:
            preds[nm][te] = P[nm]
            full = np.zeros((n, g), dtype=np.float32)
            full[te] = P[nm]
            rough = np.abs(P[nm] - full[nbr[te]].mean(1)) / g_std
            pz = (P[nm] - g_mean) / g_std
            m = len(te)
            chunks.append(pd.DataFrame({
                "spot": np.repeat(te, g).astype(np.int32),
                "gene": np.tile(np.arange(g), m).astype(np.int32),
                "predictor": nm,
                "fold": np.int16(k),
                "pred": P[nm].ravel(),
                "y": task.Y[te].ravel(),
                "err": (np.abs(task.Y[te] - P[nm]) / g_std).ravel(),
                "pred_z": pz.ravel(),
                "abs_pred_z": np.abs(pz).ravel(),
                "disagree": disagree.ravel(),
                "roughness": rough.ravel(),
                "g_mean": np.tile(g_mean, m), "g_std": np.tile(g_std, m),
                "g_zero": np.tile(g_zero, m), "g_r2": np.tile(g_r2, m),
                "g_autocorr": np.tile(g_auto, m),
                "nbr_resid": nbr_resid.ravel(),
                "knn_dist": np.repeat(knn_dist, g), "hetero": np.repeat(hetero, g),
            }))

    rows = pd.concat(chunks, ignore_index=True)
    float_cols = rows.select_dtypes("float64").columns
    rows[float_cols] = rows[float_cols].astype(np.float32)
    rows["predictor"] = rows["predictor"].astype("category")
    return AuditTable(task.name, list(task.genes), names, rows, task.X, task.Y,
                      preds, spot_fold, dict(task.meta), nbr)
