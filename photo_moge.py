"""Photo -> 3D Gaussian scene from Microsoft MoGe-2 (MIT code and weights).

A commercially licensed stand-in for Apple SHARP (research-only weights). MoGe-2
predicts a metric point map and the camera from one photo; each pixel becomes a small
Gaussian. SHARP also hallucinates what hides behind foreground objects; here that is
approximated by dropping unreliable depth-edge pixels and extending the background
under foreground edges with inpainted colour (a one-layer "3D photo").

Usage: ml-sharp/.venv/bin/python photo_moge.py input/canyon.jpg [stem]
Writes output/<stem>.ply/.jpg/.json in the same layout the viewer uses for SHARP.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
MODEL_ID = "Ruicheng/moge-2-vitl-normal"
MAX_SIDE = 1280
EDGE_RATIO = 1.04
EXTEND_PX = 24
SKY_FACTOR = 3.0
C0 = 0.28209479177387814

_model = None


def load_model():
    global _model
    if _model is None:
        from moge.model.v2 import MoGeModel

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = MoGeModel.from_pretrained(MODEL_ID).to(device).eval()
    return _model


def load_rgb(path: Path) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = min(1.0, MAX_SIDE / max(img.size))
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    return np.asarray(img)


def infer(rgb: np.ndarray) -> dict:
    model = load_model()
    device = next(model.parameters()).device
    x = torch.from_numpy(rgb).float().div(255).permute(2, 0, 1).to(device)
    with torch.no_grad():
        # fp16 autocast mixes dtypes on MPS ("Half input, float bias"); run in fp32.
        out = model.infer(x, use_fp16=False)
    return {k: v.cpu().numpy() for k, v in out.items() if torch.is_tensor(v)}


def build_gaussians(rgb: np.ndarray, pred: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Returns centres (OpenCV camera axes), per-splat sigma, colours, focal in px."""
    h, w = rgb.shape[:2]
    K = pred["intrinsics"]  # normalised: fx relative to width, cx in [0, 1]
    fx, fy, cx, cy = K[0, 0] * w, K[1, 1] * h, K[0, 2] * w, K[1, 2] * h
    depth = pred["depth"].astype(np.float64)
    valid = pred["mask"].astype(bool) & np.isfinite(depth) & (depth > 0)

    # Sky / unbounded pixels: a distant backdrop instead of holes.
    far = SKY_FACTOR * float(np.percentile(depth[valid], 99)) if valid.any() else 100.0
    depth = np.where(valid, depth, far)

    # Pixels straddling a depth jump have blended, unreliable depth: drop them.
    dmax = ndimage.maximum_filter(depth, size=3)
    dmin = ndimage.minimum_filter(depth, size=3)
    edge = (dmax / dmin) > EDGE_RATIO
    keep = ~edge

    # Background extension: just inside a foreground silhouette, add a splat on the
    # farther surface nearby, coloured by inpainting the foreground away.
    bg_depth = ndimage.maximum_filter(depth, size=2 * EXTEND_PX + 1)
    near_edge = ndimage.binary_dilation(edge, iterations=EXTEND_PX)
    occluder = near_edge & (bg_depth > depth * 1.08)
    inpaint_mask = (occluder | edge).astype(np.uint8) * 255
    bg_rgb = cv2.inpaint(rgb, inpaint_mask, 9, cv2.INPAINT_TELEA)

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy, np.ones_like(xs)], axis=-1)

    def layer(mask, d, colours):
        pts = rays[mask] * d[mask][:, None]
        sigma = 0.65 * d[mask] / fx  # about one pixel footprint
        return pts, sigma, colours[mask]

    p1, s1, c1 = layer(keep, depth, rgb)
    p2, s2, c2 = layer(occluder, bg_depth, bg_rgb)
    return np.concatenate([p1, p2]), np.concatenate([s1, s2]), np.concatenate([c1, c2]), float(fx)


def write_ply(path: Path, xyz: np.ndarray, sigma: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros((n, len(fields)), dtype=np.float32)
    data[:, 0:3] = xyz
    data[:, 3:6] = (rgb.astype(np.float32) / 255 - 0.5) / C0
    data[:, 6] = 4.0  # sigmoid -> 0.98
    data[:, 7:10] = np.log(np.maximum(sigma, 1e-6))[:, None]
    data[:, 10] = 1.0
    header = "ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n"
    header += "".join(f"property float {f}\n" for f in fields) + "end_header\n"
    with path.open("wb") as fh:
        fh.write(header.encode())
        fh.write(data.tobytes())


def convert(src: Path, stem: str) -> dict:
    t0 = time.time()
    rgb = load_rgb(src)
    pred = infer(rgb)
    xyz, sigma, colours, f = build_gaussians(rgb, pred)
    infer_s = time.time() - t0
    write_ply(OUTPUT_DIR / f"{stem}.ply", xyz, sigma, colours)
    Image.fromarray(rgb).save(OUTPUT_DIR / f"{stem}.jpg", quality=90)
    z = xyz[:, 2]
    h, w = rgb.shape[:2]
    pct = np.percentile(z, [1, 2, 5, 10, 25, 50, 75, 95]).round(3).tolist()
    meta = {
        "name": stem,
        "ply": f"/output/{stem}.ply",
        "preview": f"/output/{stem}.jpg",
        "focalPx": f,
        "width": w,
        "height": h,
        "numSplats": int(len(xyz)),
        "depth": dict(zip(["p1", "p2", "p5", "p10", "p25", "p50", "p75", "p95"], pct)),
        "nearAll": round(float(np.percentile(z, 2)), 3),
        "inferenceSeconds": round(infer_s, 2),
        "model": "MoGe-2",
    }
    (OUTPUT_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    src = Path(sys.argv[1])
    stem = sys.argv[2] if len(sys.argv) > 2 else f"{src.stem}_moge"
    m = convert(src, stem)
    print(json.dumps({k: m[k] for k in ("name", "numSplats", "focalPx", "inferenceSeconds")}, ensure_ascii=False))
