"""Public upload + viewing hub for Spatial Scene (stdlib only).

The public server only stores uploads and serves results; all processing happens on a
worker (the owner's Mac) that polls this hub over HTTPS:

  visitor  --upload-->  hub (queue)  <--claim / download input--  worker
  visitor  <--viewer + result--  hub  <--progress / result files--  worker

Run: HUB_TOKEN=<secret> python3 hub.py   (listens on 127.0.0.1:8090 behind Caddy)
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
VIEWER_DIR = Path(os.environ.get("HUB_VIEWER", ROOT / "viewer"))
DATA_DIR = Path(os.environ.get("HUB_DATA", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
TOKEN = os.environ.get("HUB_TOKEN", "")
HOST = os.environ.get("HUB_HOST", "127.0.0.1")
PORT = int(os.environ.get("HUB_PORT", "8090"))

MAX_MB = {"photo": 25, "video": 300}
# Photo -> 3D uses Apple SHARP, whose model license is non-commercial research only, so
# the public hub accepts orbit videos unless photos are explicitly enabled.
ALLOWED_KINDS = set(os.environ.get("HUB_KINDS", "video").split(","))
EXTENSIONS = {
    "photo": {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"},
    "video": {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"},
}
RESULT_FILES = {"scene.sog", "scene.ply", "preview.jpg", "backdrop.jpg"}
UPLOADS_PER_HOUR = 6
PENDING_PER_IP = 3
MAX_QUEUE = 40
MIN_FREE_BYTES = 3 * 1024**3
STALE_SECONDS = 45 * 60
WORKER_ONLINE_SECONDS = 120
ID_RE = re.compile(r"[A-Za-z0-9_-]{6,40}")

LOGGER = logging.getLogger("hub")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".sog")
mimetypes.add_type("application/octet-stream", ".ply")
mimetypes.add_type("application/octet-stream", ".task")


class Store:
    """Jobs live as data/jobs/<id>/job.json plus their files; one lock guards state."""

    def __init__(self) -> None:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        for path in JOBS_DIR.glob("*/job.json"):
            try:
                job = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            self.jobs[job["id"]] = job
        self.worker_seen = 0.0
        self.recent: dict[str, list[float]] = {}

    def dir(self, job_id: str) -> Path:
        return JOBS_DIR / job_id

    def save(self, job: dict) -> None:
        job["updated"] = time.time()
        path = self.dir(job["id"]) / "job.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1))
        tmp.replace(path)

    def public(self, job: dict) -> dict:
        out = {k: job.get(k) for k in ("id", "kind", "state", "stage", "progress", "message", "error", "created")}
        if job["state"] == "queued":
            out["ahead"] = sum(
                1 for j in self.jobs.values() if j["state"] in ("queued", "processing") and j["created"] < job["created"]
            )
        if job["state"] == "done":
            out["meta"] = job.get("meta")
        out["workerOnline"] = time.time() - self.worker_seen < WORKER_ONLINE_SECONDS
        return out

    def allow_upload(self, ip: str) -> str | None:
        now = time.time()
        times = [t for t in self.recent.get(ip, []) if now - t < 3600]
        self.recent[ip] = times
        if len(times) >= UPLOADS_PER_HOUR:
            return "上传太频繁，请一小时后再试"
        pending = sum(1 for j in self.jobs.values() if j.get("ip") == ip and j["state"] in ("queued", "processing"))
        if pending >= PENDING_PER_IP:
            return "你已有任务在排队，请等它们完成后再上传"
        if sum(1 for j in self.jobs.values() if j["state"] == "queued") >= MAX_QUEUE:
            return "当前排队的任务太多，请稍后再试"
        if shutil.disk_usage(DATA_DIR).free < MIN_FREE_BYTES:
            return "服务器存储空间不足，请稍后再试"
        return None

    def claim(self) -> dict | None:
        now = time.time()
        self.worker_seen = now
        for job in self.jobs.values():
            # A worker that slept or crashed mid-job: hand the job out again.
            if job["state"] == "processing" and now - job.get("updated", now) > STALE_SECONDS:
                job.update(state="queued", stage="queued", message="重新排队")
                self.save(job)
        queued = sorted((j for j in self.jobs.values() if j["state"] == "queued"), key=lambda j: j["created"])
        if not queued:
            return None
        job = queued[0]
        job.update(state="processing", stage="claimed", progress=0.0, message="已开始处理")
        self.save(job)
        return job


STORE = Store()


class Handler(SimpleHTTPRequestHandler):
    server_version = "SpatialHub/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    # ------------------------------------------------------------ helpers

    def log_message(self, fmt, *args):
        if args and "/api/" in str(args[0]) and "/api/job/" not in str(args[0]):
            LOGGER.info("%s %s", self.client_ip(), fmt % args)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        if urlparse(self.path).path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def client_ip(self) -> str:
        # Only trust the proxy header from the local reverse proxy.
        if self.client_address[0] == "127.0.0.1":
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return self.client_address[0]

    def _json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message, status=HTTPStatus.BAD_REQUEST):
        return self._json({"error": message}, status)

    def _authorized(self) -> bool:
        given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return bool(TOKEN) and secrets.compare_digest(given, TOKEN)

    def _receive(self, dest: Path, limit: int) -> int:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > limit:
            raise ValueError(f"文件大小不符合要求（最大 {limit // 1024**2} MB）")
        tmp = dest.with_name(dest.name + ".part")
        remaining = length
        with tmp.open("wb") as fh:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("上传中断")
                fh.write(chunk)
                remaining -= len(chunk)
        tmp.replace(dest)
        return length

    def _read_json(self, limit=256 * 1024) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(length) or b"{}")

    # ------------------------------------------------------------ routing

    def translate_path(self, path: str) -> str:
        clean = unquote(urlparse(path).path)
        m = re.fullmatch(r"/scenes/([A-Za-z0-9_-]+)/([\w.]+)", clean)
        if m and ID_RE.fullmatch(m.group(1)) and m.group(2) in RESULT_FILES:
            return str(STORE.dir(m.group(1)) / m.group(2))
        if clean.startswith("/scenes/"):
            return str(VIEWER_DIR / "__missing__")
        return super().translate_path(path)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/api/config":
            return self._json({"mode": "hub", "kinds": sorted(ALLOWED_KINDS), "maxPhotoMB": MAX_MB["photo"],
                               "maxVideoMB": MAX_MB["video"]})
        if path == "/api/scenes":
            with STORE.lock:
                demos = [j for j in STORE.jobs.values() if j.get("demo") and j["state"] == "done"]
            demos.sort(key=lambda j: j.get("order", 0))
            return self._json([j["meta"] for j in demos])
        m = re.fullmatch(r"/api/job/([A-Za-z0-9_-]+)", path)
        if m:
            with STORE.lock:
                job = STORE.jobs.get(m.group(1))
                return self._json(STORE.public(job)) if job else self._error("找不到这个任务", HTTPStatus.NOT_FOUND)
        if path.startswith("/api/worker/"):
            return self._worker_get(path)
        if path.startswith("/api/"):
            return self._error("not found", HTTPStatus.NOT_FOUND)
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/upload":
            return self._upload()
        if path.startswith("/api/worker/"):
            return self._worker_post(path)
        return self._error("not found", HTTPStatus.NOT_FOUND)

    def do_PUT(self):
        path = urlparse(self.path).path
        if path.startswith("/api/worker/"):
            return self._worker_post(path)
        return self._error("not found", HTTPStatus.NOT_FOUND)

    # ------------------------------------------------------------ visitors

    def _upload(self):
        q = parse_qs(urlparse(self.path).query)
        kind = q.get("kind", [""])[0]
        name = q.get("name", ["upload"])[0][:120]
        suffix = Path(name).suffix.lower()
        if kind not in ALLOWED_KINDS:
            return self._error("公网版只支持上传环绕视频")
        if kind not in EXTENSIONS or suffix not in EXTENSIONS[kind]:
            return self._error("不支持的文件类型")
        ip = self.client_ip()
        with STORE.lock:
            refusal = STORE.allow_upload(ip)
            if refusal:
                return self._error(refusal, HTTPStatus.TOO_MANY_REQUESTS)
            STORE.recent.setdefault(ip, []).append(time.time())
        job_id = secrets.token_urlsafe(9)
        jdir = STORE.dir(job_id)
        jdir.mkdir(parents=True)
        try:
            size = self._receive(jdir / f"input{suffix}", MAX_MB[kind] * 1024**2)
        except (ValueError, OSError) as exc:
            shutil.rmtree(jdir, ignore_errors=True)
            return self._error(str(exc))
        job = {
            "id": job_id, "kind": kind, "name": Path(name).stem[:60], "input": f"input{suffix}", "size": size,
            "ip": ip, "created": time.time(), "state": "queued", "stage": "queued", "progress": 0.0,
            "message": "排队中", "error": None, "meta": None,
        }
        with STORE.lock:
            STORE.jobs[job_id] = job
            STORE.save(job)
        LOGGER.info("upload %s %s %.1f MB from %s", job_id, kind, size / 1e6, ip)
        return self._json({"id": job_id})

    # ------------------------------------------------------------ worker

    def _worker_get(self, path):
        if not self._authorized():
            return self._error("unauthorized", HTTPStatus.UNAUTHORIZED)
        m = re.fullmatch(r"/api/worker/input/([A-Za-z0-9_-]+)", path)
        if not m:
            return self._error("not found", HTTPStatus.NOT_FOUND)
        with STORE.lock:
            job = STORE.jobs.get(m.group(1))
        src = STORE.dir(job["id"]) / job["input"] if job else None
        if not src or not src.exists():
            return self._error("no input", HTTPStatus.NOT_FOUND)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(src.stat().st_size))
        self.end_headers()
        with src.open("rb") as fh:
            shutil.copyfileobj(fh, self.wfile, 1024 * 1024)

    def _worker_post(self, path):
        if not self._authorized():
            return self._error("unauthorized", HTTPStatus.UNAUTHORIZED)
        if path == "/api/worker/claim":
            with STORE.lock:
                job = STORE.claim()
                return self._json({k: job[k] for k in ("id", "kind", "name", "input", "size")} if job else {})
        if path == "/api/worker/demo":
            body = self._read_json()
            name = re.sub(r"[^\w-]", "_", str(body.get("name", "demo")))[:40]
            job_id = f"demo-{name}"
            STORE.dir(job_id).mkdir(parents=True, exist_ok=True)
            job = {
                "id": job_id, "kind": body.get("kind", "photo"), "name": name, "input": "", "size": 0, "ip": "",
                "created": time.time(), "state": "processing", "stage": "upload", "progress": 0.0, "message": "",
                "error": None, "meta": None, "demo": True, "order": int(body.get("order", 0)),
            }
            with STORE.lock:
                STORE.jobs[job_id] = job
                STORE.save(job)
            return self._json({"id": job_id})
        m = re.fullmatch(r"/api/worker/(progress|done|fail)/([A-Za-z0-9_-]+)", path)
        f = re.fullmatch(r"/api/worker/file/([A-Za-z0-9_-]+)/([\w.]+)", path)
        if f:
            job_id, name = f.groups()
            if name not in RESULT_FILES or job_id not in STORE.jobs:
                return self._error("bad file")
            try:
                self._receive(STORE.dir(job_id) / name, 400 * 1024**2)
            except (ValueError, OSError) as exc:
                return self._error(str(exc))
            return self._json({"ok": True})
        if not m:
            return self._error("not found", HTTPStatus.NOT_FOUND)
        action, job_id = m.groups()
        body = self._read_json()
        with STORE.lock:
            job = STORE.jobs.get(job_id)
            if not job:
                return self._error("unknown job", HTTPStatus.NOT_FOUND)
            STORE.worker_seen = time.time()
            if action == "progress":
                job.update(stage=body.get("stage", job["stage"]), progress=float(body.get("progress", 0)),
                           message=str(body.get("message", ""))[:200])
            elif action == "done":
                meta = body.get("meta") or {}
                meta["job"] = job_id
                meta["ply"] = f"/scenes/{job_id}/scene.sog"
                meta["preview"] = f"/scenes/{job_id}/preview.jpg"
                if (STORE.dir(job_id) / "backdrop.jpg").exists():
                    meta["backdrop"] = f"/scenes/{job_id}/backdrop.jpg"
                job.update(state="done", stage="done", progress=1.0, message="完成", meta=meta)
                if job.get("input"):
                    (STORE.dir(job_id) / job["input"]).unlink(missing_ok=True)
            else:
                job.update(state="error", stage="error", error=str(body.get("error", "处理失败"))[:300])
            STORE.save(job)
        return self._json({"ok": True})


def main() -> None:
    if not TOKEN:
        raise SystemExit("HUB_TOKEN is required")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    LOGGER.info("Spatial hub on http://%s:%d (viewer %s, data %s)", HOST, PORT, VIEWER_DIR, DATA_DIR)
    server.serve_forever()


if __name__ == "__main__":
    main()
