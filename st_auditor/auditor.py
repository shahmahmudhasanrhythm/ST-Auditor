"""The auditor: a model that predicts how wrong *another* model's prediction is.

Input, for one (spot, gene, predictor):
    - the descriptors from crossfit.DESCRIPTORS
    - a few principal components of the tile's image features (what the tissue
      looks like)
    - which predictor made the prediction (ridge, knn, ...)
Output:
    - the expected error, in units of the gene's spread

It is a gradient-boosted tree ensemble (HistGradientBoostingRegressor). Trees
suit this job: the inputs are a mix of very different quantities, and failure
rules are naturally "if-then" ("if the gene is hidden AND the region is immune,
expect a big error").

The auditor never sees gene *names* or task names, only descriptions of them.
That is what lets one auditor, trained on some organs, audit a new organ with
genes it has never seen.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor

from .crossfit import DESCRIPTORS, AuditTable


def _standardise(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


class Auditor:
    def __init__(self, n_pcs: int = 8, max_rows: int = 400_000, seed: int = 0,
                 max_iter: int = 300, learning_rate: float = 0.08,
                 max_leaf_nodes: int = 31, use_image: bool = True):
        self.n_pcs = n_pcs
        self.max_rows = max_rows
        self.seed = seed
        self.use_image = use_image
        self.hgb_kwargs = dict(max_iter=max_iter, learning_rate=learning_rate,
                               max_leaf_nodes=max_leaf_nodes, early_stopping=True,
                               validation_fraction=0.1, random_state=seed)

    # ------------------------------------------------------------------ design
    @property
    def feature_names(self) -> list[str]:
        pcs = [f"img_pc{i + 1}" for i in range(self.n_pcs)] if self.use_image else []
        return DESCRIPTORS + pcs + ["predictor"]

    def _design(self, table: AuditTable, row_idx=None) -> np.ndarray:
        rows = table.rows if row_idx is None else table.rows.iloc[row_idx]
        cols = [rows[c].to_numpy(np.float32) for c in DESCRIPTORS]
        if self.use_image:
            if table.spot_X.shape[1] != self.n_in_features_:
                raise ValueError(
                    f"{table.task}: image features have {table.spot_X.shape[1]} dims, "
                    f"auditor was trained on {self.n_in_features_}. Use the same image encoder.")
            pcs = self.pca_.transform(_standardise(table.spot_X)).astype(np.float32)
            spot = rows["spot"].to_numpy()
            cols += [pcs[spot, i] for i in range(self.n_pcs)]
        codes = rows["predictor"].astype(str).map(self.pred_codes_).to_numpy(np.float32)  # unseen model -> NaN = "unknown"
        cols.append(codes)
        return np.column_stack(cols)

    # --------------------------------------------------------------------- fit
    def fit(self, tables: list[AuditTable]) -> "Auditor":
        rng = np.random.default_rng(self.seed)
        names = sorted({nm for t in tables for nm in t.predictor_names})
        self.pred_codes_ = {nm: float(i) for i, nm in enumerate(names)}

        if self.use_image:
            dims = {t.spot_X.shape[1] for t in tables}
            if len(dims) != 1:
                raise ValueError(f"tasks have different image-feature sizes {dims}")
            self.n_in_features_ = dims.pop()
            sample = []
            for t in tables:
                Xs = _standardise(t.spot_X)
                take = rng.choice(len(Xs), size=min(5000, len(Xs)), replace=False)
                sample.append(Xs[take])
            sample = np.vstack(sample)
            self.pca_ = PCA(n_components=min(self.n_pcs, sample.shape[1]), random_state=self.seed).fit(sample)
            self.n_pcs = self.pca_.n_components_

        per_table = max(1, self.max_rows // len(tables))
        Xs, ys = [], []
        for t in tables:
            n = len(t.rows)
            idx = rng.choice(n, size=min(per_table, n), replace=False)
            Xs.append(self._design(t, idx))
            ys.append(np.log1p(t.rows["err"].to_numpy(np.float32)[idx]))
        X, y = np.vstack(Xs), np.concatenate(ys)

        cat = np.zeros(X.shape[1], dtype=bool)
        cat[-1] = True  # the predictor identity is a category, not a number
        self.model_ = HistGradientBoostingRegressor(categorical_features=cat, **self.hgb_kwargs)
        self.model_.fit(X, y)
        return self

    # ------------------------------------------------------------------- score
    def score(self, table: AuditTable, batch: int = 500_000) -> np.ndarray:
        """Predicted error for every row of the table (higher = trust less)."""
        out = np.empty(len(table.rows), dtype=np.float32)
        for s in range(0, len(table.rows), batch):
            idx = np.arange(s, min(s + batch, len(table.rows)))
            out[idx] = np.expm1(self.model_.predict(self._design(table, idx)))
        return out
