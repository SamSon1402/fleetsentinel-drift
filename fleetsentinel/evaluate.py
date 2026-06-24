"""Does drift actually predict silent accuracy decay? Validate it.

    python -m fleetsentinel.evaluate --config configs/default.yaml

Runs the fleet, then reports:
  - rank correlation between drift (PSI / MMD) and true accuracy,
  - how well the PSI alarm recovers the truly-degraded sites (precision/recall),
without ever using labels to raise the alarm.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from .config import Config
from .fleet import run_fleet
from .models import ContaminationDetector
from .monitor import DriftMonitor


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def run(cfg: Config) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = ContaminationDetector(cfg.data.channels, cfg.detector.width,
                                     cfg.detector.embed_dim).to(device)
    detector.load_state_dict(torch.load(cfg.detector.checkpoint, map_location=device))
    monitor = DriftMonitor.load(cfg.serve.reference_stats)
    records = run_fleet(cfg, detector, monitor, device)
    return pd.DataFrame([asdict(r) for r in records])


def report(cfg: Config, df: pd.DataFrame) -> None:
    print("\n=== Fleet status ===")
    print(df["status"].value_counts().to_string())

    print("\n=== Mean accuracy by drift status ===")
    by = df.groupby("status").agg(sites=("accuracy", "size"),
                                  mean_accuracy=("accuracy", "mean"),
                                  mean_psi=("psi", "mean")).round(3)
    print(by.to_string())

    rho_psi = _spearman(df["psi"].to_numpy(), df["accuracy"].to_numpy())
    rho_mmd = _spearman(df["mmd"].to_numpy(), df["accuracy"].to_numpy())
    print(f"\nSpearman(drift, accuracy):  PSI={rho_psi:+.3f}   MMD={rho_mmd:+.3f}")
    print("(strongly negative = drift predicts accuracy loss, without labels)")

    # PSI/MMD alarm vs ground-truth degradation. "drift" is the alarm;
    # "watch" is a softer pre-alert and is reported separately.
    alarm = df["status"] == "drift"
    degraded = df["accuracy"] < cfg.fleet.degraded_accuracy
    tp = int((alarm & degraded).sum()); fp = int((alarm & ~degraded).sum())
    fn = int((~alarm & degraded).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print(f"\nDrift alarm vs sites truly below {cfg.fleet.degraded_accuracy:.0%} accuracy:")
    print(f"  precision={prec:.2f}  recall={rec:.2f}  (tp={tp} fp={fp} fn={fn})")
    n_watch = int((df["status"] == "watch").sum())
    print(f"  (+{n_watch} sites in 'watch' — drifting early, not yet below the floor)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    df = run(cfg)
    report(cfg, df)
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nper-site report -> {args.out}")


if __name__ == "__main__":
    main()
