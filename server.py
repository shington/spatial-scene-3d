"""Photo -> 3D Gaussian Splat spatial scene server.

Serves the web viewer and converts uploaded photos into 3DGS scenes with
Apple SHARP (https://github.com/apple/ml-sharp). The model is loaded once and
kept in memory, so each conversion takes a few seconds on Apple Silicon.

Run:  ml-sharp/.venv/bin/python server.py  ->  http://localhost:8765
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image
from plyfile import PlyData

import capture
from outpaint import Outpainter

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
WORK_DIR = ROOT / "work"
VIEWER_DIR = ROOT / "viewer"
PORT = 8765

LOGGER = logging.getLogger("spatial")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".ply")


class SharpEngine:
    """Lazily loads SHARP and runs single-image inference."""

    def __init__(self) -> None:
        self._predictor = None
        self._device = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        import torch
        from sharp.cli.predict import DEFAULT_MODEL_URL
        from sharp.models import PredictorParams, create_predictor

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        LOGGER.info("Loading SHARP on %s ...", device)
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        predictor.eval().to(device)
        self._predictor, self._device = predictor, device

    def warmup(self) -> None:
        with self._lock:
            if self._predictor is None:
                self._load()

    def predict(self, image: np.ndarray, f_px: float, stem: str) -> tuple[Path, float]:
        import torch
        from sharp.cli.predict import predict_image
        from sharp.utils.gaussians import save_ply

        with self._lock:
            if self._predictor is None:
                self._load()
            height, width = image.shape[:2]
            t0 = time.time()
            gaussians = predict_image(self._predictor, image, f_px, torch.device(self._device))
            infer_s = time.time() - t0
            ply_path = OUTPUT_DIR / f"{stem}.ply"
            save_ply(gaussians, f_px, (height, width), ply_path)
        return ply_path, infer_s

    def convert(self, image_path: Path, stem: str) -> dict:
        from sharp.utils import io

        image, _, f_px = io.load_rgb(image_path)
        ply_path, infer_s = self.predict(image, f_px, stem)
        Image.fromarray(image).save(OUTPUT_DIR / f"{stem}.jpg", quality=90)
        meta = write_meta(ply_path)
        meta["inferenceSeconds"] = round(infer_s, 2)
        (OUTPUT_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2))
        return meta

    def convert_wide(self, scene: str) -> dict:
        """Outpaint an existing scene's photo and rebuild it with a wider field of view."""
        src_meta = json.loads((OUTPUT_DIR / f"{scene}.json").read_text())
        image = np.asarray(Image.open(OUTPUT_DIR / f"{scene}.jpg").convert("RGB"))
        t0 = time.time()
        wide, core = OUTPAINTER.outpaint(image)
        outpaint_s = time.time() - t0
        stem = f"{scene}_wide"
        Image.fromarray(wide).save(OUTPUT_DIR / f"{stem}_backdrop.jpg", quality=90)
        # Same focal length on a bigger canvas = same camera, wider sensor.
        ply_path, infer_s = self.predict(wide, src_meta["focalPx"], stem)
        Image.fromarray(image).save(OUTPUT_DIR / f"{stem}.jpg", quality=90)
        meta = write_meta(ply_path, core)
        meta.update(
            core=core,
            backdrop=f"/output/{stem}_backdrop.jpg",
            source=scene,
            outpaintSeconds=round(outpaint_s, 1),
            inferenceSeconds=round(infer_s, 2),
        )
        (OUTPUT_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2))
        return meta


def write_meta(ply_path: Path, core: dict | None = None) -> dict:
    """Extract camera + depth statistics the viewer needs to frame the scene.

    With `core`, depth stats only cover splats projecting into the original photo,
    so an outpainted foreground does not shrink the movement range.
    """
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    x, y, z = (np.asarray(v[k], dtype=np.float32) for k in "xyz")
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    intrinsic = np.array([row[0] for row in ply["intrinsic"].data]).reshape(3, 3)
    width, height = (int(row[0]) for row in ply["image_size"].data)
    keep = opacity > 0.3
    near_all = float(np.percentile(z[keep], 2))
    if core is not None:
        zs = np.maximum(z, 1e-6)
        u = intrinsic[0, 0] * x / zs + intrinsic[0, 2]
        w = intrinsic[1, 1] * y / zs + intrinsic[1, 2]
        keep &= (u >= core["x"]) & (u < core["x"] + core["w"]) & (w >= core["y"]) & (w < core["y"] + core["h"])
    z = z[keep]
    pct = np.percentile(z, [1, 2, 5, 10, 25, 50, 75, 95]).round(3).tolist()
    meta = {
        "name": ply_path.stem,
        "ply": f"/output/{ply_path.name}",
        "preview": f"/output/{ply_path.stem}.jpg",
        "focalPx": float(intrinsic[0, 0]),
        "width": width,
        "height": height,
        "numSplats": int(v.count),
        "depth": dict(zip(["p1", "p2", "p5", "p10", "p25", "p50", "p75", "p95"], pct)),
        "nearAll": round(near_all, 3),
    }
    (ply_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
    return meta


def list_scenes() -> list[dict]:
    scenes = []
    splats = [*OUTPUT_DIR.glob("*.ply"), *OUTPUT_DIR.glob("*.sog")]
    for ply in sorted(splats, key=lambda p: p.stat().st_mtime, reverse=True):
        meta_path = ply.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else write_meta(ply)
        if not (OUTPUT_DIR / f"{ply.stem}.jpg").exists():
            src = next((p for p in INPUT_DIR.glob(f"{ply.stem}.*")), None)
            if src is not None:
                Image.open(src).convert("RGB").save(OUTPUT_DIR / f"{ply.stem}.jpg", quality=90)
        scenes.append(meta)
    return scenes


class CaptureJobs:
    """Orbit-video reconstructions take minutes, so they run in the background one at a time."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()

    def submit(self, video: Path, stem: str) -> str:
        job_id = stem
        with self._lock:
            self._jobs[job_id] = {"id": job_id, "state": "queued", "stage": "queued", "progress": 0.0,
                                  "message": "排队中", "started": time.time()}
        threading.Thread(target=self._run, args=(job_id, video, stem), daemon=True).start()
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job, elapsed=round(time.time() - job["started"], 1)) if job else None

    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            self._jobs[job_id].update(fields)

    def _run(self, job_id: str, video: Path, stem: str) -> None:
        with self._run_lock:
            self._update(job_id, state="running")

            def progress(stage: str, frac: float, message: str) -> None:
                self._update(job_id, stage=stage, progress=round(frac, 3), message=message)

            try:
                meta = capture.reconstruct(video, stem, OUTPUT_DIR, WORK_DIR, progress)
            # BaseException: a SystemExit raised inside this thread would otherwise end it
            # silently and leave the job "running" forever.
            except BaseException as exc:
                LOGGER.exception("Capture %s failed", stem)
                self._update(job_id, state="error", error=str(exc) or type(exc).__name__)
                return
            LOGGER.info("Capture %s done in %.0fs: %s", stem, meta["totalSeconds"], meta["stageSeconds"])
            self._update(job_id, state="done", progress=1.0, message="完成", meta=meta)


ENGINE = SharpEngine()
OUTPAINTER = Outpainter()
JOBS = CaptureJobs()
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def log_message(self, fmt, *args):
        if args and "/api/" in str(args[0]):
            LOGGER.info(fmt, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def translate_path(self, path: str) -> str:
        clean = unquote(urlparse(path).path)
        for prefix, base in (("/output/", OUTPUT_DIR), ("/input/", INPUT_DIR)):
            if clean.startswith(prefix):
                target = (base / clean[len(prefix):]).resolve()
                if base in target.parents:
                    return str(target)
        return super().translate_path(path)

    def _json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/scenes":
            return self._json(list_scenes())
        if path.startswith("/api/jobs/"):
            job = JOBS.get(path.rsplit("/", 1)[-1])
            return self._json(job) if job else self._json({"error": "unknown job"}, HTTPStatus.NOT_FOUND)
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/expand":
            return self._expand(parse_qs(url.query).get("scene", [""])[0])
        if url.path == "/api/capture":
            return self._capture(parse_qs(url.query).get("name", ["capture.mp4"])[0])
        if url.path != "/api/convert":
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        filename = parse_qs(url.query).get("name", ["photo.jpg"])[0]
        suffix = Path(filename).suffix.lower() or ".jpg"
        stem = re.sub(r"[^\w\-]+", "_", Path(filename).stem).strip("_")[:48] or "photo"
        stem = f"{stem}_{int(time.time()) % 100000}"
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > 80 * 1024 * 1024:
            return self._json({"error": "invalid upload size"}, HTTPStatus.BAD_REQUEST)
        image_path = INPUT_DIR / f"{stem}{suffix}"
        image_path.write_bytes(self.rfile.read(length))
        LOGGER.info("Converting %s", image_path.name)
        try:
            meta = ENGINE.convert(image_path, stem)
        except Exception as exc:  # surface model errors to the UI
            LOGGER.exception("Conversion failed")
            return self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        LOGGER.info("Done %s in %.2fs", stem, meta["inferenceSeconds"])
        return self._json(meta)

    def _capture(self, filename: str):
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            return self._json({"error": f"不支持的视频格式 {suffix}"}, HTTPStatus.BAD_REQUEST)
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > 2 * 1024**3:
            return self._json({"error": "invalid upload size"}, HTTPStatus.BAD_REQUEST)
        stem = re.sub(r"[^\w\-]+", "_", Path(filename).stem).strip("_")[:40] or "capture"
        stem = f"{stem}_orbit_{int(time.time()) % 100000}"
        video = INPUT_DIR / f"{stem}{suffix}"
        with video.open("wb") as fh:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 8 * 1024 * 1024))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        LOGGER.info("Capture job %s (%.0f MB)", stem, length / 1e6)
        return self._json({"job": JOBS.submit(video, stem)})

    def _expand(self, scene: str):
        if not re.fullmatch(r"[\w\-]+", scene) or not (OUTPUT_DIR / f"{scene}.json").exists():
            return self._json({"error": "unknown scene"}, HTTPStatus.BAD_REQUEST)
        LOGGER.info("Outpainting + rebuilding %s", scene)
        try:
            meta = ENGINE.convert_wide(scene)
        except Exception as exc:
            LOGGER.exception("Expand failed")
            return self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        LOGGER.info("Done %s: outpaint %.1fs, SHARP %.2fs", meta["name"], meta["outpaintSeconds"], meta["inferenceSeconds"])
        return self._json(meta)


def main() -> None:
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    WORK_DIR.mkdir(exist_ok=True)
    threading.Thread(target=ENGINE.warmup, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    LOGGER.info("Spatial scene viewer: http://localhost:%d", PORT)
    server.serve_forever()


if __name__ == "__main__":
    main()
