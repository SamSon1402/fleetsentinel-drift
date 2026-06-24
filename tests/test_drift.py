"""Tests for the drift metrics: correctness on known inputs."""
import numpy as np

from fleetsentinel.drift import (population_stability_index, kl_divergence,
                                 mmd_rbf, psi_status)


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    assert population_stability_index(a, b) < 0.05


def test_psi_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    small = population_stability_index(ref, rng.normal(0.3, 1, 5000))
    large = population_stability_index(ref, rng.normal(1.5, 1, 5000))
    assert large > small > 0


def test_kl_nonnegative_and_zero_for_identical():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 4000)
    assert kl_divergence(a, a) < 0.02
    assert kl_divergence(a, rng.normal(2, 1, 4000)) > 0


def test_mmd_zero_for_same_distribution_positive_for_shift():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (200, 8))
    y_same = rng.normal(0, 1, (200, 8))
    y_shift = rng.normal(2.0, 1, (200, 8))
    assert mmd_rbf(x, y_same) < mmd_rbf(x, y_shift)
    assert mmd_rbf(x, y_shift) > 0


def test_psi_status_bands():
    assert psi_status(0.05) == "healthy"
    assert psi_status(0.15) == "watch"
    assert psi_status(0.40) == "drift"
