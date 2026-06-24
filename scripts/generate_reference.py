"""Generate the clean reference corpus.

    python -m scripts.generate_reference --config configs/default.yaml
"""
from __future__ import annotations

import argparse

from fleetsentinel.config import Config
from fleetsentinel.data import generate_reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    print(f"[data] generating reference corpus under {cfg.data.root}/reference ...")
    generate_reference(cfg.data.root, cfg.data.image_size, cfg.data.n_reference,
                       cfg.data.contaminated_ratio, cfg.fleet.seed)
    print("[data] done.")


if __name__ == "__main__":
    main()
