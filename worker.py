"""Local processing worker for the public hub.

Polls the hub for uploads, processes them on this machine with the same pipeline as
the local viewer (SHARP for photos, COLMAP + Brush for orbit videos), compresses the
result to SOG and uploads it back.

Config: set SPATIAL_HUB_CONFIG to a local JSON file with "url" and "token" keys.
Run:    ml-sharp/.venv/bin/python worker.py            (loop)
        ml-sharp/.venv/bin/python worker.py demo sample_orbit [order]   (publish a local scene)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import capture
from server import ENGINE, INPUT_DIR, OUTPUT_DIR, WORK_DIR

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads(Path(os.environ.get("SPATIAL_HUB_CONFIG", Path.home() / ".spatial_hub.json")).read_text())
HUB = CONFIG["url"].rstrip("/")
TOKEN = CONFIG["token"]
SPLAT_TRANSFORM = ROOT / "tools/splat-transform/node_modules/.bin/splat-transform"
POLL_SECONDS = 5

LOGGER = logging.getLogger("worker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def api(method: str, path: str, body: bytes | dict | None = None, timeout: float = 60):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    req = urllib.request.Request(f"{HUB}{path}", data=data, method=method)
    req.add_header("Authorization", f"Bearer {TOKEN}")
    if isinstance(body, dict):
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as res:
        raw = res.read()
    return json.loads(raw) if raw else {}


def upload_file(job_id: str, name: str, path: Path) -> None:
    api("PUT", f"/api/worker/file/{job_id}/{name}", path.read_bytes(), timeout=600)


def download_input(job: dict) -> Path:
    dest = INPUT_DIR / f"hub_{job['id']}{Path(job['input']).suffix}"
    req = urllib.request.Request(f"{HUB}/api/worker/input/{job['id']}")
    req.add_header("Authorization", f"Bearer {TOKEN}")
    with urllib.request.urlopen(req, timeout=600) as res, dest.open("wb") as fh:
        while chunk := res.read(1024 * 1024):
            fh.write(chunk)
    return dest


def compress(ply: Path) -> Path:
    """PLY -> SOG: ~10x smaller, which matters on a 5 Mbps public link."""
    sog = ply.with_suffix(".sog")
    subprocess.run([str(SPLAT_TRANSFORM), "-q", "-w", str(ply), str(sog)], check=True)
    return sog


def publish(job_id: str, stem: str, meta: dict) -> None:
    """Upload a local output/<stem>.* scene as the result of hub job `job_id`."""
    upload_file(job_id, "scene.sog", compress(OUTPUT_DIR / f"{stem}.ply"))
    upload_file(job_id, "preview.jpg", OUTPUT_DIR / f"{stem}.jpg")
    backdrop = OUTPUT_DIR / f"{stem}_backdrop.jpg"
    if backdrop.exists():
        upload_file(job_id, "backdrop.jpg", backdrop)
    meta = {k: v for k, v in meta.items() if k not in ("ply", "preview", "backdrop")}
    api("POST", f"/api/worker/done/{job_id}", {"meta": meta})


class Reporter:
    """Throttled progress updates to the hub (and keeps the job from looking stale)."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.last = 0.0
        self.stage = None

    def __call__(self, stage: str, frac: float, message: str) -> None:
        now = time.time()
        if stage == self.stage and now - self.last < 3 and frac < 1:
            return
        self.last = now
        self.stage = stage
        try:
            api("POST", f"/api/worker/progress/{self.job_id}", {"stage": stage, "progress": frac, "message": message})
        except (urllib.error.URLError, OSError) as exc:
            LOGGER.warning("progress update failed: %s", exc)


def process(job: dict) -> None:
    job_id = job["id"]
    report = Reporter(job_id)
    report("download", 0, "下载原文件")
    src = download_input(job)
    stem = f"hub_{job_id}"
    LOGGER.info("job %s: %s %.1f MB", job_id, job["kind"], job["size"] / 1e6)
    if job["kind"] == "photo":
        report("photo", 0.1, "SHARP 正在推理 3D 空间")
        meta = ENGINE.convert(src, stem)
    else:
        meta = capture.reconstruct(src, stem, OUTPUT_DIR, WORK_DIR, report)
    report("upload", 0.95, "上传结果")
    meta["name"] = job.get("name") or stem
    publish(job_id, stem, meta)
    LOGGER.info("job %s done", job_id)


def run_forever() -> None:
    LOGGER.info("worker polling %s", HUB)
    while True:
        try:
            job = api("POST", "/api/worker/claim", {})
        except (urllib.error.URLError, OSError) as exc:
            LOGGER.warning("hub unreachable: %s", exc)
            time.sleep(30)
            continue
        if not job:
            time.sleep(POLL_SECONDS)
            continue
        try:
            process(job)
        except Exception as exc:  # report and keep serving the queue
            LOGGER.exception("job %s failed", job["id"])
            try:
                api("POST", f"/api/worker/fail/{job['id']}", {"error": str(exc).splitlines()[0][:300]})
            except (urllib.error.URLError, OSError):
                pass


def publish_demo(stem: str, order: int = 0) -> None:
    meta = json.loads((OUTPUT_DIR / f"{stem}.json").read_text())
    job_id = api("POST", "/api/worker/demo", {"name": stem, "kind": meta.get("kind", "photo"), "order": order})["id"]
    publish(job_id, stem, meta)
    LOGGER.info("demo %s published as %s", stem, job_id)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "demo":
        publish_demo(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        run_forever()
