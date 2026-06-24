"""Train the reference detector and fit the DriftMonitor on its embeddings.

    python -m fleetsentinel.train_detector --config configs/default.yaml

Produces the detector checkpoint and a serialised reference monitor (reference.npz)
that serving and the fleet sweep both load.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from .config import Config
from .data import LabeledImageDataset
from .models import ContaminationDetector
from .monitor import DriftMonitor
from .utils_seed import set_seed


def resolve_device(choice: str = "auto") -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(cfg: Config) -> None:
    set_seed(cfg.fleet.seed)
    device = resolve_device()

    ds = LabeledImageDataset(f"{cfg.data.root}/reference")
    n_val = max(1, int(0.15 * len(ds)))
    tr, va = random_split(ds, [len(ds) - n_val, n_val],
                          generator=torch.Generator().manual_seed(cfg.fleet.seed))
    tr_dl = DataLoader(tr, batch_size=cfg.detector.batch_size, shuffle=True)
    va_dl = DataLoader(va, batch_size=128)

    model = ContaminationDetector(cfg.data.channels, cfg.detector.width,
                                  cfg.detector.embed_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.detector.lr)
    crit = torch.nn.CrossEntropyLoss()

    for epoch in range(cfg.detector.epochs):
        model.train()
        for x, y in tr_dl:
            opt.zero_grad(); crit(model(x.to(device)), y.to(device)).backward(); opt.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in va_dl:
                correct += int((model(x.to(device)).argmax(1).cpu() == y).sum()); total += y.numel()
        print(f"epoch {epoch}: val_acc={correct/total:.3f}")

    Path(cfg.detector.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.detector.checkpoint)
    print(f"[detector] saved -> {cfg.detector.checkpoint}")

    # fit the monitor on reference embeddings
    model.eval()
    embeds = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=128):
            embeds.append(model.embed(x.to(device)).cpu().numpy())
    ref_emb = np.concatenate(embeds)
    monitor = DriftMonitor(cfg.monitor.n_bins, cfg.monitor.mmd_ref_sample,
                           cfg.monitor.psi_watch, cfg.monitor.psi_alert,
                           cfg.monitor.mmd_watch, cfg.monitor.mmd_alert).fit(ref_emb)
    monitor.save(cfg.serve.reference_stats)
    print(f"[monitor] reference fitted on {len(ref_emb)} embeddings -> {cfg.serve.reference_stats}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    train(Config.load(args.config))


if __name__ == "__main__":
    main()
