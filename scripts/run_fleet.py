"""Run the full fleet sweep and write a per-site report.

    python -m scripts.run_fleet --config configs/default.yaml

Thin wrapper over fleetsentinel.evaluate so the headline numbers and the CSV come
from one command.
"""
from __future__ import annotations

import argparse

from fleetsentinel.config import Config
from fleetsentinel.evaluate import run, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="runs/fleet/sites.csv")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    df = run(cfg)
    report(cfg, df)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nper-site report -> {args.out}  ({len(df)} sites)")


if __name__ == "__main__":
    main()
