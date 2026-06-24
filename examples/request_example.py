"""Build a drifted site window and send it to FleetSentinel.

    python examples/request_example.py [severity]

Synthesises a zip of images at the given drift severity (default 0.6) and posts it.
"""
from __future__ import annotations

import io
import sys
import zipfile

import numpy as np
import requests
from PIL import Image

from fleetsentinel.data import render_image

API = "http://localhost:8002"


def make_window(severity: float, n: int = 40, size: int = 32) -> bytes:
    rng = np.random.default_rng(11)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(n):
            arr = render_image(rng, size, contaminated=rng.random() < 0.5, severity=severity)
            b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG")
            zf.writestr(f"{i:03d}.png", b.getvalue())
    return buf.getvalue()


def main() -> None:
    severity = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    print("health:", requests.get(f"{API}/health").json())
    z = make_window(severity)
    r = requests.post(f"{API}/ingest/site-042", files={"file": ("w.zip", z, "application/zip")})
    print(f"ingest (severity={severity}):", r.json())
    print("fleet:", requests.get(f"{API}/fleet").json()["by_status"])


if __name__ == "__main__":
    main()
