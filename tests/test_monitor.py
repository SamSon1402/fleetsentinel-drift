"""Tests for the DriftMonitor and the synthetic generator."""
import numpy as np

from fleetsentinel.monitor import DriftMonitor
from fleetsentinel.data import render_image, sample_factory_batch


def test_monitor_flags_drift_on_shifted_embeddings(tmp_path):
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, (800, 16))
    monitor = DriftMonitor().fit(ref)

    clean = monitor.score(rng.normal(0, 1, (300, 16)))
    drifted = monitor.score(rng.normal(2.0, 1, (300, 16)))

    assert clean.status != "drift"               # same distribution -> no alarm
    assert drifted.psi > 3 * max(clean.psi, 0.05)  # clear separation
    assert drifted.status == "drift"               # shifted distribution -> alarm
    assert drifted.mmd > clean.mmd


def test_monitor_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, (400, 12))
    m = DriftMonitor().fit(ref)
    path = str(tmp_path / "ref.npz")
    m.save(path)
    m2 = DriftMonitor.load(path)
    batch = rng.normal(1.0, 1, (100, 12))
    assert abs(m.score(batch).psi - m2.score(batch).psi) < 1e-9


def test_drift_severity_increases_corruption():
    rng = np.random.default_rng(2)
    clean = render_image(rng, 32, contaminated=True, severity=0.0).astype(float)
    drifted = render_image(rng, 32, contaminated=True, severity=0.8).astype(float)
    # heavy drift reduces contrast (std) of the frame
    assert drifted.std() < clean.std()


def test_sample_factory_batch_shapes():
    rng = np.random.default_rng(3)
    imgs, labels = sample_factory_batch(rng, 32, 20, severity=0.3)
    assert imgs.shape == (20, 32, 32, 3)
    assert labels.shape == (20,) and set(np.unique(labels)).issubset({0, 1})
