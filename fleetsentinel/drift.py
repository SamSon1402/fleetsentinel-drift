"""Distribution-drift metrics.

Three complementary views of how far a factory's feature distribution has moved
from the reference:

- population_stability_index (PSI): the standard production drift metric on a
  1-D signal. Bands: <0.10 stable, 0.10-0.25 watch, >=0.25 significant drift.
- kl_divergence: histogram KL on the same 1-D signal.
- mmd_rbf: a proper *multivariate* two-sample statistic (Maximum Mean Discrepancy
  with an RBF kernel, median-heuristic bandwidth). Catches drift that 1-D
  projections miss.

We monitor the detector's embeddings: drift is measured where the model "sees".
"""
from __future__ import annotations

import numpy as np


def _bin_edges(reference: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile edges from the reference (equal-mass bins), with open tails."""
    qs = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(reference, qs)
    edges[0], edges[-1] = -np.inf, np.inf
    return np.unique(edges)


def _hist(values: np.ndarray, edges: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    p = counts.astype(np.float64) + eps
    return p / p.sum()


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               n_bins: int = 10) -> float:
    """PSI = sum (curr% - ref%) * ln(curr% / ref%) over reference quantile bins."""
    edges = _bin_edges(reference, n_bins)
    ref_p = _hist(reference, edges)
    cur_p = _hist(current, edges)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def kl_divergence(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """KL(current || reference) on shared reference-quantile bins."""
    edges = _bin_edges(reference, n_bins)
    ref_p = _hist(reference, edges)
    cur_p = _hist(current, edges)
    return float(np.sum(cur_p * np.log(cur_p / ref_p)))


def _median_bandwidth(x: np.ndarray, y: np.ndarray, cap: int = 200) -> float:
    z = np.vstack([x[:cap], y[:cap]])
    d2 = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    med = np.median(d2[d2 > 0])
    return float(np.sqrt(med / 2)) if med > 0 else 1.0


def _rbf(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def mmd_rbf(x: np.ndarray, y: np.ndarray, sigma: float | None = None) -> float:
    """Unbiased MMD^2 between samples x (reference) and y (current), RBF kernel."""
    m, n = len(x), len(y)
    if m < 2 or n < 2:
        return 0.0
    if sigma is None:
        sigma = _median_bandwidth(x, y)
    kxx, kyy, kxy = _rbf(x, x, sigma), _rbf(y, y, sigma), _rbf(x, y, sigma)
    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)
    term_xx = kxx.sum() / (m * (m - 1))
    term_yy = kyy.sum() / (n * (n - 1))
    term_xy = kxy.mean()
    return float(max(term_xx + term_yy - 2 * term_xy, 0.0))


def psi_status(psi: float, watch: float = 0.10, alert: float = 0.25) -> str:
    if psi >= alert:
        return "drift"
    if psi >= watch:
        return "watch"
    return "healthy"


def mmd_status(mmd: float, watch: float = 0.10, alert: float = 0.20) -> str:
    """Status from the multivariate MMD statistic. In a confident detector's tight
    embedding space, MMD is a smoother graded drift signal than PSI (which behaves
    as a sensitive binary tripwire)."""
    if mmd >= alert:
        return "drift"
    if mmd >= watch:
        return "watch"
    return "healthy"
