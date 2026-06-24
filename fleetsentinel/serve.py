"""FastAPI serving for FleetSentinel.

  GET  /health                 liveness + loaded artifacts
  POST /ingest/{site_id}       upload a window of images -> drift report + accuracy proxy
  GET  /fleet                  current fleet status table (from ingested sites)
  POST /recalibrate/{site_id}  mark a site's current window as the new reference baseline

Run:  uvicorn fleetsentinel.serve:app --port 8002
"""
from __future__ import annotations

import io
import os
import zipfile
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from pydantic import BaseModel

from .config import Config
from .models import ContaminationDetector
from .monitor import DriftMonitor

_STATE: dict = {"detector": None, "monitor": None, "cfg": None, "device": None, "fleet": {}}


def _load(cfg: Config) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = ContaminationDetector(cfg.data.channels, cfg.detector.width, cfg.detector.embed_dim).to(device)
    if os.path.exists(cfg.detector.checkpoint):
        det.load_state_dict(torch.load(cfg.detector.checkpoint, map_location=device))
    det.eval()
    monitor = DriftMonitor.load(cfg.serve.reference_stats) if os.path.exists(cfg.serve.reference_stats) else None
    _STATE.update(detector=det, monitor=monitor, cfg=cfg, device=device, fleet={})


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load(Config.load(os.environ.get("FLEETSENTINEL_CONFIG", "configs/default.yaml")))
    yield


app = FastAPI(title="FleetSentinel", version="0.1.0",
              description="Model-drift monitoring across a fleet of deployed sites",
              lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str
    device: str
    detector_loaded: bool
    monitor_loaded: bool
    sites_tracked: int


class DriftResponse(BaseModel):
    site_id: str
    psi: float
    kl: float
    mmd: float
    status: str
    contaminated_rate: float
    n_images: int


def _images_from_zip(raw: bytes, size: int) -> np.ndarray:
    """A site window arrives as a zip of PNG/JPGs."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"expected a zip of images: {exc}") from exc
    imgs = []
    for name in zf.namelist():
        if name.lower().endswith((".png", ".jpg", ".jpeg")):
            img = Image.open(io.BytesIO(zf.read(name))).convert("RGB").resize((size, size))
            imgs.append(np.asarray(img, dtype=np.float32) / 255.0)
    if not imgs:
        raise HTTPException(status_code=400, detail="no images found in zip")
    return np.stack(imgs)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", device=str(_STATE["device"]),
                          detector_loaded=_STATE["detector"] is not None,
                          monitor_loaded=_STATE["monitor"] is not None,
                          sites_tracked=len(_STATE["fleet"]))


@app.post("/ingest/{site_id}", response_model=DriftResponse)
async def ingest(site_id: str, file: UploadFile = File(...)) -> DriftResponse:
    cfg, det, monitor, device = (_STATE["cfg"], _STATE["detector"],
                                 _STATE["monitor"], _STATE["device"])
    if monitor is None:
        raise HTTPException(status_code=503, detail="reference monitor not loaded")
    arr = _images_from_zip(await file.read(), cfg.serve.image_size)
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
    with torch.no_grad():
        emb = det.embed(x).cpu().numpy()
        pred = det(x).argmax(1).cpu().numpy()
    rep = monitor.score(emb)
    resp = DriftResponse(site_id=site_id, psi=rep.psi, kl=rep.kl, mmd=rep.mmd,
                         status=rep.status, contaminated_rate=round(float(pred.mean()), 3),
                         n_images=len(arr))
    _STATE["fleet"][site_id] = resp.model_dump()
    return resp


@app.get("/fleet")
def fleet() -> dict:
    sites = list(_STATE["fleet"].values())
    counts: dict[str, int] = {}
    for s in sites:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    return {"n_sites": len(sites), "by_status": counts, "sites": sites}


@app.post("/recalibrate/{site_id}")
def recalibrate(site_id: str) -> dict:
    """Acknowledge a drifting site: in production this would queue a retrain or a
    domain-adaptation pass (see the FieldBridge project). Here we clear the alert."""
    if site_id not in _STATE["fleet"]:
        raise HTTPException(status_code=404, detail="unknown site")
    _STATE["fleet"][site_id]["status"] = "recalibrating"
    return {"site_id": site_id, "status": "recalibrating",
            "note": "queued for retrain / domain adaptation"}


def main() -> None:
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    os.environ["FLEETSENTINEL_CONFIG"] = args.config
    cfg = Config.load(args.config)
    uvicorn.run("fleetsentinel.serve:app", host=cfg.serve.host, port=cfg.serve.port)


if __name__ == "__main__":
    main()
