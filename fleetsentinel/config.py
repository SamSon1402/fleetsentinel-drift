"""Typed configuration for FleetSentinel."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data"
    image_size: int = 32
    channels: int = 3
    n_reference: int = 1500     # reference (training-domain) labelled images
    contaminated_ratio: float = 0.5


@dataclass
class DetectorConfig:
    width: int = 32
    embed_dim: int = 128        # penultimate feature size used for drift
    epochs: int = 8
    lr: float = 1e-3
    batch_size: int = 64
    checkpoint: str = "runs/detector/detector.pt"


@dataclass
class MonitorConfig:
    n_bins: int = 10            # PSI/KL histogram bins (deciles)
    mmd_ref_sample: int = 200   # reference points subsampled for MMD
    # PSI bands (industry-standard): <0.10 stable, 0.10-0.25 watch, >=0.25 drifting
    psi_watch: float = 0.10
    psi_alert: float = 0.25
    mmd_watch: float = 0.10
    mmd_alert: float = 0.20


@dataclass
class FleetConfig:
    n_factories: int = 200
    batch_per_factory: int = 60     # images each site reports per window
    p_healthy: float = 0.55         # share of sites with ~no drift
    p_watch: float = 0.25
    p_drift: float = 0.20
    seed: int = 1402
    # a site counts as "truly degraded" if its accuracy drops below this
    degraded_accuracy: float = 0.80


@dataclass
class ServeConfig:
    detector_ckpt: str = "runs/detector/detector.pt"
    reference_stats: str = "runs/monitor/reference.npz"
    image_size: int = 32
    host: str = "0.0.0.0"
    port: int = 8002


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    fleet: FleetConfig = field(default_factory=FleetConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            data=DataConfig(**raw.get("data", {})),
            detector=DetectorConfig(**raw.get("detector", {})),
            monitor=MonitorConfig(**raw.get("monitor", {})),
            fleet=FleetConfig(**raw.get("fleet", {})),
            serve=ServeConfig(**raw.get("serve", {})),
        )

    def dump(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
