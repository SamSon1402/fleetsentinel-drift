"""API tests — boot with a freshly-fitted monitor and exercise the endpoints."""
import io
import zipfile

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from fleetsentinel import serve
from fleetsentinel.config import Config
from fleetsentinel.monitor import DriftMonitor


def _client(tmp_ref):
    cfg = Config()
    cfg.serve.reference_stats = tmp_ref
    serve._load(cfg)
    # inject a fitted monitor (no trained detector needed to exercise the contract)
    rng = np.random.default_rng(0)
    serve._STATE["monitor"] = DriftMonitor().fit(rng.normal(0, 1, (500, cfg.detector.embed_dim)))
    return TestClient(serve.app)


def _zip_of_images(n=12, size=32):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(n):
            arr = (np.random.rand(size, size, 3) * 255).astype("uint8")
            b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG")
            zf.writestr(f"{i}.png", b.getvalue())
    return buf.getvalue()


def test_health_and_ingest_and_fleet(tmp_path):
    client = _client(str(tmp_path / "ref.npz"))
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/ingest/site-001", files={"file": ("w.zip", _zip_of_images(), "application/zip")})
    assert r.status_code == 200
    body = r.json()
    for k in ("psi", "kl", "mmd", "status", "contaminated_rate"):
        assert k in body

    fleet = client.get("/fleet").json()
    assert fleet["n_sites"] == 1

    rc = client.post("/recalibrate/site-001").json()
    assert rc["status"] == "recalibrating"


def test_ingest_rejects_non_zip(tmp_path):
    client = _client(str(tmp_path / "ref.npz"))
    r = client.post("/ingest/site-002", files={"file": ("x.zip", b"not-a-zip", "application/zip")})
    assert r.status_code == 400
