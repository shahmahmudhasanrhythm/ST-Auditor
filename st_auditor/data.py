"""The one data format everything in ST-Auditor uses.

A *task* is one tissue type / organ (for example, HEST-Benchmark's "IDC" breast
cancer task). It holds, for every spot:

    X        image features of the H&E tile under that spot   (n_spots, n_features)
    Y        log1p-normalised expression of the task's genes  (n_spots, n_genes)
    coords   (x, y) position of the spot on its slide         (n_spots, 2)
    slide    which slide the spot came from                   (n_spots,)
    patient  which patient the slide came from                (n_spots,)

Patients matter: every split in this project is by patient, so a model is never
scored on a patient it saw during training. Splitting by spot would leak, because
neighbouring spots of the same slide look almost identical.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class STTask:
    name: str
    X: np.ndarray
    Y: np.ndarray
    coords: np.ndarray
    slide: np.ndarray
    patient: np.ndarray
    genes: list[str]
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        n = self.X.shape[0]
        for arr_name in ("Y", "coords", "slide", "patient"):
            arr = getattr(self, arr_name)
            if arr.shape[0] != n:
                raise ValueError(f"{self.name}: {arr_name} has {arr.shape[0]} rows, X has {n}")
        if self.Y.shape[1] != len(self.genes):
            raise ValueError(f"{self.name}: Y has {self.Y.shape[1]} columns but {len(self.genes)} gene names")
        self.X = np.asarray(self.X, dtype=np.float32)
        self.Y = np.asarray(self.Y, dtype=np.float32)
        self.coords = np.asarray(self.coords, dtype=np.float32)
        self.slide = np.asarray(self.slide).astype(str)
        self.patient = np.asarray(self.patient).astype(str)
        self.genes = [str(g) for g in self.genes]

    @property
    def n_spots(self) -> int:
        return self.X.shape[0]

    @property
    def n_genes(self) -> int:
        return self.Y.shape[1]

    @property
    def patients(self) -> np.ndarray:
        return np.unique(self.patient)

    def subset(self, idx: np.ndarray) -> "STTask":
        return STTask(self.name, self.X[idx], self.Y[idx], self.coords[idx],
                      self.slide[idx], self.patient[idx], list(self.genes), dict(self.meta))

    def spatial_neighbors(self, k: int = 6) -> np.ndarray:
        """Indices (n_spots, k) of each spot's k nearest spots on the *same slide*.

        Spots with fewer than k slide-mates are padded with their own index, so
        averaging over neighbours is always defined.
        """
        out = np.tile(np.arange(self.n_spots)[:, None], (1, k))
        for s in np.unique(self.slide):
            idx = np.where(self.slide == s)[0]
            if len(idx) < 2:
                continue
            kk = min(k + 1, len(idx))
            nn = NearestNeighbors(n_neighbors=kk).fit(self.coords[idx])
            _, nbr = nn.kneighbors(self.coords[idx])
            nbr = idx[nbr[:, 1:]]  # drop self
            out[idx, : nbr.shape[1]] = nbr
        return out


def save_task(task: STTask, path: str) -> None:
    np.savez_compressed(
        path, name=task.name, X=task.X, Y=task.Y, coords=task.coords,
        slide=task.slide, patient=task.patient, genes=np.array(task.genes),
    )


def load_task(path: str) -> STTask:
    z = np.load(path, allow_pickle=False)
    return STTask(
        name=str(z["name"]), X=z["X"], Y=z["Y"], coords=z["coords"],
        slide=z["slide"], patient=z["patient"], genes=list(z["genes"]),
    )
