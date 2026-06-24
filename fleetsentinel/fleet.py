"""Fleet simulator.

Builds a fleet of N factories, assigns each a drift severity, streams a window of
images per site through the deployed detector, and records — for every site — the
drift report and the *true* accuracy (available only because this is a simulation;
in production you would not have these labels, which is the whole point of drift
monitoring).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import Config
from .data import sample_factory_batch, SEVERITY_BANDS
from .models import ContaminationDetector
from .monitor import DriftMonitor, DriftReport


@dataclass
class SiteRecord:
    site_id: str
    band: str
    severity: float
    accuracy: float
    psi: float
    kl: float
    mmd: float
    status: str


def assign_severity(rng: np.random.Generator, cfg: Config) -> tuple[str, float]:
    r = rng.random()
    if r < cfg.fleet.p_healthy:
        band = "healthy"
    elif r < cfg.fleet.p_healthy + cfg.fleet.p_watch:
        band = "watch"
    else:
        band = "drift"
    lo, hi = SEVERITY_BANDS[band]
    return band, float(rng.uniform(lo, hi))


@torch.no_grad()
def _embed_and_predict(detector, images_u8: np.ndarray, device):
    x = torch.from_numpy(images_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    emb = detector.embed(x).cpu().numpy()
    pred = detector(x).argmax(1).cpu().numpy()
    return emb, pred


def run_fleet(cfg: Config, detector: ContaminationDetector, monitor: DriftMonitor,
              device="cpu") -> list[SiteRecord]:
    rng = np.random.default_rng(cfg.fleet.seed)
    detector.eval()
    records: list[SiteRecord] = []
    for i in range(cfg.fleet.n_factories):
        band, severity = assign_severity(rng, cfg)
        imgs, labels = sample_factory_batch(
            rng, cfg.data.image_size, cfg.fleet.batch_per_factory, severity,
            cfg.data.contaminated_ratio)
        emb, pred = _embed_and_predict(detector, imgs, device)
        acc = float((pred == labels).mean())
        report: DriftReport = monitor.score(emb)
        records.append(SiteRecord(
            site_id=f"site-{i+1:03d}", band=band, severity=round(severity, 3),
            accuracy=round(acc, 4), psi=report.psi, kl=report.kl, mmd=report.mmd,
            status=report.status))
    return records
