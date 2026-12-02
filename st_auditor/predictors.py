"""The H&E -> gene expression models that the auditor will audit.

They are deliberately different from each other, because the auditor's job is to
learn *where each kind of model fails*:

    ridge          linear model on PCA of the tile features. This is exactly the
                   HEST-Benchmark protocol (PCA + ridge), so it is the standard
                   baseline every paper reports.
    ridge_context  ridge on the tile *and* the average of its spatial neighbours,
                   like context-aware models (DeepSpot, TRIPLEX).
    knn            retrieval: copy the expression of the most similar training
                   tiles, like BLEEP and other contrastive/retrieval methods.
    mlp            a small neural network: non-linear, can overfit.

External models (STFlow, DeepSpot, ...) can be audited too: save their
out-of-fold predictions and pass them in (see `crossfit.build_audit_table`).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _pca(n_features, n_samples, cap):
    return PCA(n_components=max(1, min(cap, n_features, n_samples - 1)), random_state=0)


class Predictor:
    """Common interface: fit on (X, context, Y), predict from (X, context)."""

    uses_context = False

    def __init__(self, seed: int = 0):
        self.seed = seed

    def _inputs(self, X, ctx):
        return np.hstack([X, ctx]) if self.uses_context else X

    def fit(self, X, ctx, Y):
        Z = self._inputs(X, ctx)
        self.y_mean_ = Y.mean(0)
        self.y_std_ = Y.std(0) + 1e-6
        self.model_ = self._make(Z.shape[1], Z.shape[0])
        self.model_.fit(Z, (Y - self.y_mean_) / self.y_std_)
        return self

    def predict(self, X, ctx):
        out = self.model_.predict(self._inputs(X, ctx))
        return np.asarray(out).reshape(len(X), -1) * self.y_std_ + self.y_mean_

    def _make(self, n_features, n_samples):
        raise NotImplementedError


class Ridge(Predictor):
    def _make(self, n_features, n_samples):
        return make_pipeline(StandardScaler(), _pca(n_features, n_samples, 256),
                             RidgeCV(alphas=np.logspace(-2, 4, 13)))


class RidgeContext(Ridge):
    uses_context = True


class KNN(Predictor):
    def _make(self, n_features, n_samples):
        return make_pipeline(StandardScaler(), _pca(n_features, n_samples, 32),
                             KNeighborsRegressor(n_neighbors=min(15, n_samples), weights="distance"))


class MLP(Predictor):
    def _make(self, n_features, n_samples):
        return make_pipeline(
            StandardScaler(), _pca(n_features, n_samples, 64),
            MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True,
                         max_iter=300, random_state=self.seed),
        )


PREDICTORS = {"ridge": Ridge, "ridge_context": RidgeContext, "knn": KNN, "mlp": MLP}


def make_predictor(name: str, seed: int = 0) -> Predictor:
    if name not in PREDICTORS:
        raise KeyError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}")
    return PREDICTORS[name](seed=seed)
