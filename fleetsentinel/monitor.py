"""DriftMonitor — fit on reference embeddings, score live batches.

The monitor reduces high-dim embeddings to a 1-D drift signal (projection onto the
reference's top principal component) for PSI/KL, and keeps a reference subsample
for the multivariate MMD test. Reference statistics are serialisable so the same
monitor can be loaded at serving time.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .drift import population_stability_index, kl_divergence, mmd_rbf, mmd_status


@dataclass
class DriftReport:
    psi: float
    kl: float
    mmd: float
    status: str
    n: int

    def to_dict(self) -> dict:
        return asdict(self)


class DriftMonitor:
    def __init__(self, n_bins: int = 10, mmd_ref_sample: int = 200,
                 psi_watch: float = 0.10, psi_alert: float = 0.25,
                 mmd_watch: float = 0.10, mmd_alert: float = 0.20,
                 n_components: int = 8) -> None:
        self.n_bins = n_bins
        self.mmd_ref_sample = mmd_ref_sample
        self.psi_watch = psi_watch
        self.psi_alert = psi_alert
        self.mmd_watch = mmd_watch
        self.mmd_alert = mmd_alert
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.pcs_: np.ndarray | None = None          # [k, d] top components
        self.ref_signals_: np.ndarray | None = None  # [n, k] reference projections
        self.ref_embed_: np.ndarray | None = None

    def fit(self, reference_embeddings: np.ndarray) -> "DriftMonitor":
        X = np.asarray(reference_embeddings, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # top-k principal components -> a k-dim drift signal (PSI averaged over them)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.pcs_ = vt[:k]
        self.ref_signals_ = Xc @ self.pcs_.T          # [n, k]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X), size=min(self.mmd_ref_sample, len(X)), replace=False)
        self.ref_embed_ = X[idx]
        return self

    def _project(self, embeddings: np.ndarray) -> np.ndarray:
        return (np.asarray(embeddings, dtype=np.float64) - self.mean_) @ self.pcs_.T

    def score(self, embeddings: np.ndarray) -> DriftReport:
        if self.pcs_ is None:
            raise RuntimeError("monitor not fitted — call fit(reference_embeddings)")
        emb = np.asarray(embeddings, dtype=np.float64)
        cur = self._project(emb)                       # [n, k]
        k = self.pcs_.shape[0]
        psis = [population_stability_index(self.ref_signals_[:, j], cur[:, j], self.n_bins)
                for j in range(k)]
        kls = [kl_divergence(self.ref_signals_[:, j], cur[:, j], self.n_bins)
               for j in range(k)]
        psi = float(np.mean(psis))                     # mean PSI across components
        kl = float(np.mean(kls))
        cap = self.mmd_ref_sample
        mmd = mmd_rbf(self.ref_embed_, emb[:cap])
        return DriftReport(psi=round(psi, 5), kl=round(kl, 5), mmd=round(mmd, 6),
                           status=mmd_status(mmd, self.mmd_watch, self.mmd_alert),
                           n=len(emb))

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, mean=self.mean_, pcs=self.pcs_, ref_signals=self.ref_signals_,
                 ref_embed=self.ref_embed_, n_bins=self.n_bins,
                 mmd_ref_sample=self.mmd_ref_sample, n_components=self.n_components,
                 psi_watch=self.psi_watch, psi_alert=self.psi_alert,
                 mmd_watch=self.mmd_watch, mmd_alert=self.mmd_alert)

    @classmethod
    def load(cls, path: str) -> "DriftMonitor":
        d = np.load(path, allow_pickle=True)
        m = cls(int(d["n_bins"]), int(d["mmd_ref_sample"]),
                float(d["psi_watch"]), float(d["psi_alert"]),
                float(d["mmd_watch"]), float(d["mmd_alert"]), int(d["n_components"]))
        m.mean_, m.pcs_ = d["mean"], d["pcs"]
        m.ref_signals_, m.ref_embed_ = d["ref_signals"], d["ref_embed"]
        return m
