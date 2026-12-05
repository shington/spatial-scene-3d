"""Orbit video -> trained 3D Gaussian Splat scene (Remy-style capture), fully local.

ffmpeg frames -> sharpest frame per slot -> COLMAP SIFT + matching -> global mapper
(GLOMAP) -> undistort -> Brush training on Metal -> orbit metadata for the viewer.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
BRUSH = ROOT / "tools/brush/brush-app-aarch64-apple-darwin/brush_app"
COLMAP = shutil.which("colmap") or "/opt/homebrew/bin/colmap"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

Progress = Callable[[str, float, str], None]
CHECKPOINTS = 5
NARROW_ARC_DEG = 25.0


@dataclass
class CaptureOptions:
    num_frames: int = 150
    candidates_per_frame: int = 3
    max_size: int = 1600
    # On the truck test (M4 Pro) 6k steps @1080 trained in 4.8 min and looked close to
    # 10k @1280 (12.9 min).
    train_steps: int = 6000
    train_resolution: int = 1080
    max_splats: int = 800_000
    sh_degree: int = 3


@dataclass
class StageTimer:
    times: dict[str, float] = field(default_factory=dict)
    _t0: float = field(default_factory=time.time)

    def mark(self, name: str) -> None:
        t = time.time()
        self.times[name] = round(t - self._t0, 1)
        self._t0 = t


class CaptureError(RuntimeError):
    pass


def _run(cmd: list[str], log: Path, on_line: Callable[[str], None] | None = None) -> None:
    with log.open("a") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))}\n")
        fh.flush()
        proc = subprocess.Popen(
            [str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        buf = ""
        while chunk := proc.stdout.read(256):
            fh.write(chunk)
            buf += chunk
            # Progress bars redraw with \r, so split on both.
            *lines, buf = re.split(r"[\r\n]", buf)
            if on_line:
                for line in lines:
                    on_line(line)
        if proc.wait() != 0:
            tail = log.read_text()[-1500:]
            raise CaptureError(f"{Path(cmd[0]).name} {cmd[1] if len(cmd) > 1 else ''} failed:\n{tail}")


# ---------------------------------------------------------------- frames


def _sharpness(rgb: np.ndarray) -> float:
    g = np.asarray(Image.fromarray(rgb).convert("L").resize((480, 270)), dtype=np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def _probe(video: Path) -> tuple[float, int, int, float]:
    """Duration, display size (after the rotation ffmpeg applies on decode) and frame rate."""
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate:stream_side_data=rotation:stream_tags=rotate:format=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    st = info["streams"][0]
    rot = int(st.get("tags", {}).get("rotate", 0))
    for sd in st.get("side_data_list", []):
        rot = int(sd.get("rotation", rot))
    w, h = st["width"], st["height"]
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, _, den = st.get("avg_frame_rate", "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(num) > 0 else 30.0
    return float(info["format"]["duration"]), w, h, fps


def extract_frames(video: Path, work: Path, opt: CaptureOptions, log: Path) -> list[Path]:
    """Sample ~num_frames evenly in time, keeping the sharpest of each slot's candidates.

    Frames stream through memory and only each slot's winner is written, so candidate
    frames never touch the disk.
    """
    duration, w, h, native_fps = _probe(video)
    k = min(1.0, opt.max_size / max(w, h))
    w, h = int(round(w * k / 2)) * 2, int(round(h * k / 2)) * 2
    # Never sample faster than the video itself: duplicated frames have zero baseline,
    # which breaks camera solving on short or low-frame-rate clips.
    native_total = max(1, int(duration * native_fps))
    num_frames = min(opt.num_frames, native_total)
    candidates = max(1, min(opt.candidates_per_frame, native_total // num_frames))
    fps = min(native_fps, num_frames * candidates / max(duration, 0.1))
    expected = max(1, int(duration * fps))
    images = work / "images"
    images.mkdir()
    with log.open("a") as fh:
        proc = subprocess.Popen(
            [FFMPEG, "-v", "error", "-i", str(video), "-vf", f"fps={fps:.4f},scale={w}:{h}",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=fh,
        )
        assert proc.stdout is not None
        size = w * h * 3
        best: tuple[float, np.ndarray] | None = None
        slot = 0
        saved = 0
        i = 0
        while len(buf := proc.stdout.read(size)) == size:
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            s = min(num_frames - 1, i * num_frames // expected)
            if s != slot and best is not None:
                Image.fromarray(best[1]).save(images / f"{saved:04d}.jpg", quality=95)
                saved += 1
                best = None
            slot = s
            score = _sharpness(frame)
            if best is None or score > best[0]:
                best = (score, frame)
            i += 1
        if best is not None:
            Image.fromarray(best[1]).save(images / f"{saved:04d}.jpg", quality=95)
            saved += 1
        if proc.wait() != 0:
            raise CaptureError("ffmpeg 解码视频失败")
    if saved < 20:
        raise CaptureError(f"视频太短，只抽到 {saved} 帧")
    return sorted(images.glob("*.jpg"))


# ---------------------------------------------------------------- COLMAP


def _weak_links(db: Path, num_images: int, seconds_per_frame: float, min_inliers: int = 60) -> list[str]:
    """Video timestamps where consecutive frames barely match: where the orbit breaks."""
    import sqlite3

    con = sqlite3.connect(db)
    names = dict(con.execute("select image_id, name from images"))
    inliers = {}
    for pair_id, rows in con.execute("select pair_id, rows from two_view_geometries"):
        a, b = sorted(int(names[i][:4]) for i in divmod(pair_id, 2147483647))
        if b == a + 1:
            inliers[a] = rows
    con.close()
    return [f"{(i + 1) * seconds_per_frame:.1f}s（第 {i}–{i + 1} 帧，{inliers.get(i, 0)} 个匹配点）"
            for i in range(num_images - 1) if inliers.get(i, 0) < min_inliers]


def solve_cameras(work: Path, num_images: int, log: Path, progress: Progress,
                  seconds_per_frame: float) -> Path:
    db = work / "database.db"
    images = work / "images"
    progress("features", 0.0, "提取特征点")
    _run([
        COLMAP, "feature_extractor", "--database_path", db, "--image_path", images,
        "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV",
        "--FeatureExtraction.use_gpu", "0", "--SiftExtraction.max_num_features", "4096",
    ], log)
    progress("matching", 0.0, "匹配相邻帧")
    # Neighbours plus power-of-two offsets: linear cost, and the long offsets tie the
    # end of an orbit back to its start.
    _run([
        COLMAP, "sequential_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "0",
        "--SequentialMatching.overlap", "12", "--SequentialMatching.quadratic_overlap", "1",
    ], log)

    # Incremental SfM first: on the truck test the global mapper was slower and flipped
    # look-alike views (two sides of a car) into ghost copies. multiple_models lets it
    # retry from another seed pair when the first one stalls, and the looser
    # registration thresholds carry it across texture-poor stretches (a glossy object's
    # back against a white table) instead of splitting the orbit in two.
    progress("mapping", 0.0, "求解相机位置")
    best = _map(COLMAP, "mapper", work / "sparse", db, images, log, [
        "--Mapper.ba_use_gpu", "0", "--Mapper.multiple_models", "1",
        "--Mapper.init_min_tri_angle", "8",
        "--Mapper.abs_pose_min_num_inliers", "15", "--Mapper.abs_pose_min_inlier_ratio", "0.1",
    ])
    if best is None or not _trajectory_ok(best, work, num_images, log):
        progress("mapping", 0.5, "增量建图不完整，改用全局建图")
        best = _map(COLMAP, "global_mapper", work / "sparse_global", db, images, log, [
            "--GlobalMapper.gp_use_gpu", "0", "--GlobalMapper.ba_ceres_use_gpu", "0",
        ])
        if best is None or not _trajectory_ok(best, work, num_images, log):
            weak = _weak_links(db, num_images, seconds_per_frame)
            where = "；薄弱处：" + "、".join(weak) if weak else ""
            raise CaptureError(f"相机位置求解失败：画面重叠不够、纹理太少，或拍摄时移动太快{where}")

    progress("undistort", 0.0, "去畸变")
    dataset = work / "dataset"
    _run([
        COLMAP, "image_undistorter", "--image_path", images, "--input_path", best,
        "--output_path", dataset, "--output_type", "COLMAP",
    ], log)
    sparse0 = dataset / "sparse" / "0"
    sparse0.mkdir(parents=True, exist_ok=True)
    for f in (dataset / "sparse").glob("*.bin"):
        shutil.move(f, sparse0 / f.name)
    _run([COLMAP, "model_converter", "--input_path", sparse0, "--output_path", work, "--output_type", "TXT"], log)
    # On a test scene with a window, this lifted the outdoor region from 26.3 to 28.3 dB
    # PSNR at no extra training time.
    seeded = add_background_points(work, dataset)
    with log.open("a") as fh:
        fh.write(f"\n# seeded {seeded} background points\n")
    return dataset


def _map(colmap: str, command: str, out: Path, db: Path, images: Path, log: Path, extra: list[str]) -> Path | None:
    out.mkdir()
    try:
        _run([colmap, command, "--database_path", db, "--image_path", images, "--output_path", out, *extra], log)
    except CaptureError:
        return None
    models = [p for p in out.iterdir() if p.is_dir() and (p / "images.bin").exists()]
    return max(models, key=lambda p: (p / "images.bin").stat().st_size) if models else None


def _trajectory_ok(model: Path, work: Path, num_images: int, log: Path) -> bool:
    """Video frames are sequential, so a correct solve is a smooth path covering most frames."""
    txt = work / f"check_{model.parent.name}"
    txt.mkdir(exist_ok=True)
    _run([COLMAP, "model_converter", "--input_path", model, "--output_path", txt, "--output_type", "TXT"], log)
    cams = read_cameras(txt)
    C = cams["centers"]
    steps = np.linalg.norm(np.diff(C, axis=0), axis=1)
    med = float(np.median(steps)) + 1e-9
    jumps = int((steps > 6 * med).sum())
    ok = len(C) >= 0.8 * num_images and jumps <= max(1, len(C) // 100)
    with log.open("a") as fh:
        fh.write(f"\n# trajectory {model}: posed {len(C)}/{num_images}, jumps {jumps}, ok={ok}\n")
    return ok


def read_cameras(work: Path) -> dict:
    """Camera centres, optical axes and up vectors in COLMAP world space."""
    lines = [ln for ln in (work / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    centers, forwards, ups, rights, names = [], [], [], [], []
    for ln in lines[::2]:
        parts = ln.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
        R = _quat_to_rot(qw, qx, qy, qz)
        centers.append(-R.T @ np.array([tx, ty, tz]))
        forwards.append(R.T @ np.array([0.0, 0.0, 1.0]))
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))
        rights.append(R.T @ np.array([1.0, 0.0, 0.0]))
        names.append(parts[9])
    order = np.argsort(names)
    cam_line = next(ln for ln in (work / "cameras.txt").read_text().splitlines() if ln and not ln.startswith("#"))
    _, _, w, h, fx, fy, *_ = cam_line.split()
    return {
        "centers": np.array(centers)[order],
        "forwards": np.array(forwards)[order],
        "ups": np.array(ups)[order],
        "rights": np.array(rights)[order],
        "names": [names[i] for i in order],
        "width": int(w),
        "height": int(h),
        "fy": float(fy),
    }


def add_background_points(work: Path, dataset: Path, frames_used: int = 30, grid: tuple[int, int] = (48, 27),
                          depth_factor: float = 8.0) -> int:
    """Seed far-away scenery (the view out a window, a skyline) that SfM cannot triangulate.

    Over a handheld path distant content has no parallax, so SfM leaves it without
    points and training only grows a few huge blurry splats there. Each sampled view
    gets a grid of points pushed far out along its pixel rays, coloured from the
    photo; where nearer geometry covers them they stay hidden and get pruned.
    """
    cams = read_cameras(work)
    pts = read_points(work)
    cam = next(ln for ln in (work / "cameras.txt").read_text().splitlines() if ln and not ln.startswith("#")).split()
    w, h = int(cam[2]), int(cam[3])
    fx, fy, cx, cy = map(float, cam[4:8])
    C, F = cams["centers"], cams["forwards"]
    rights = cams["rights"]
    downs = -cams["ups"]
    far = depth_factor * float(np.percentile(np.linalg.norm(pts - C.mean(axis=0), axis=1), 95)) if pts is not None else 50.0
    us = (np.arange(grid[0]) + 0.5) * w / grid[0]
    vs = (np.arange(grid[1]) + 0.5) * h / grid[1]
    uu, vv = np.meshgrid(us, vs)
    new_xyz, new_rgb = [], []
    for i in np.linspace(0, len(C) - 1, min(frames_used, len(C))).astype(int):
        img = np.asarray(Image.open(dataset / "images" / cams["names"][i]).convert("RGB"))
        rays = (F[i][None, None] + ((uu - cx) / fx)[..., None] * rights[i] + ((vv - cy) / fy)[..., None] * downs[i])
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        new_xyz.append((C[i] + far * rays).reshape(-1, 3))
        new_rgb.append(img[vv.astype(int).clip(0, h - 1), uu.astype(int).clip(0, w - 1)].reshape(-1, 3))
    xyz = np.concatenate(new_xyz)
    rgb = np.concatenate(new_rgb)
    _append_points_bin(dataset / "sparse" / "0" / "points3D.bin", xyz, rgb)
    return len(xyz)


def _append_points_bin(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Append track-less points to a COLMAP points3D.bin."""
    import struct

    data = bytearray(path.read_bytes())
    (count,) = struct.unpack_from("<Q", data, 0)
    # Point ids only need to be unique; start above anything COLMAP used.
    offset, max_id = 8, 0
    for _ in range(count):
        (pid,) = struct.unpack_from("<Q", data, offset)
        max_id = max(max_id, pid)
        (track_len,) = struct.unpack_from("<Q", data, offset + 8 + 24 + 3 + 8)
        offset += 8 + 24 + 3 + 8 + 8 + 8 * track_len
    out = bytearray(struct.pack("<Q", count + len(xyz)))
    out += data[8:]
    for k, (p, c) in enumerate(zip(xyz, rgb)):
        out += struct.pack("<Q3d3BdQ", max_id + 1 + k, *p, *(int(x) for x in c), 0.0, 0)
    path.write_bytes(bytes(out))


def read_points(work: Path) -> np.ndarray | None:
    path = work / "points3D.txt"
    if not path.exists():
        return None
    rows = [ln.split(maxsplit=4)[1:4] for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    return np.array(rows, dtype=np.float64) if rows else None


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def world_up(cams: dict) -> np.ndarray:
    """Gravity direction, from the camera right vectors staying level.

    Averaging the cameras' own up vectors tilts the result toward wherever the camera
    pitched (filming down at an object over a partial arc). Handheld video rarely
    rolls, so true up is the direction most perpendicular to every right vector.
    """
    mean_up = cams["ups"].mean(axis=0)
    mean_up /= np.linalg.norm(mean_up)
    R = cams["rights"]
    vals, vecs = np.linalg.eigh(R.T @ R)
    if vals[1] > 4 * vals[0]:
        up = vecs[:, 0]
    else:
        # Right vectors nearly parallel (camera never turned): only the plane
        # perpendicular to them is known, so take the mean up's component in it.
        plane = vecs[:, :2]
        up = plane @ (plane.T @ mean_up)
    up /= np.linalg.norm(up)
    return up if up @ mean_up > 0 else -up


def orbit_params(cams: dict, points: np.ndarray | None = None) -> dict:
    """Pivot = point closest to every optical axis (what the camera kept circling).

    On a narrow arc the axes are nearly parallel and that point is ill-defined, so the
    pivot falls back to the median depth of the sparse points straight ahead.
    """
    C, F = cams["centers"], cams["forwards"]
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, f in zip(C, F):
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ c
    target = np.linalg.lstsq(A, b, rcond=None)[0]
    f_mean = F.mean(axis=0)
    f_mean /= np.linalg.norm(f_mean)
    spread = float(np.degrees(np.arccos(np.clip(F @ f_mean, -1, 1)).max()))
    if spread < NARROW_ARC_DEG and points is not None and len(points):
        c_mean = C.mean(axis=0)
        depth = (points - c_mean) @ f_mean
        target = c_mean + f_mean * float(np.median(depth[depth > 0]))
    up = world_up(cams)
    radius = float(np.median(np.linalg.norm(C - target, axis=1)))

    # Azimuth the capture covered = full circle minus the largest unfilmed gap.
    flat = C - target
    flat -= np.outer(flat @ up, up)
    e1 = flat[0] / np.linalg.norm(flat[0])
    az = np.sort(np.arctan2(flat @ np.cross(up, e1), flat @ e1))
    gaps = np.diff(np.concatenate([az, az[:1] + 2 * np.pi]))
    arc = float(np.degrees(2 * np.pi - gaps.max()))
    return {
        "target": target.round(5).tolist(),
        "up": up.round(5).tolist(),
        "radius": round(radius, 5),
        "arcDegrees": round(arc),
        "fovY": round(float(np.degrees(2 * np.arctan(cams["height"] / 2 / cams["fy"]))), 2),
        "aspect": round(cams["width"] / cams["height"], 4),
        "forward0": F[0].round(5).tolist(),
        "cameras": C.round(4).tolist(),
    }


# ---------------------------------------------------------------- training


def train(dataset: Path, out_dir: Path, opt: CaptureOptions, log: Path, progress: Progress) -> Path:
    out_dir.mkdir(parents=True)
    steps = opt.train_steps
    every = max(500, steps // CHECKPOINTS)
    done = threading.Event()

    ckpt = out_dir / "checkpoint.ply"

    def watch() -> None:
        # Brush prints no progress without a TTY; each periodic export rewrites the same
        # checkpoint, so counting finished rewrites gives the step without deleting files.
        exports = 0
        seen = None
        while not done.wait(2.0):
            try:
                mtime = ckpt.stat().st_mtime
            except FileNotFoundError:
                continue
            if mtime != seen and time.time() - mtime > 1.0:
                seen = mtime
                exports += 1
                step = min(exports * every, steps)
                progress("training", step / steps, f"Brush 训练中 {step}/{steps}")

    progress("training", 0.0, "Brush 训练中")
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        _run([
            BRUSH, dataset,
            "--total-steps", steps,
            "--export-every", every,
            "--export-path", out_dir,
            "--export-name", ckpt.name,
            "--max-splats", opt.max_splats,
            "--sh-degree", opt.sh_degree,
            "--max-resolution", opt.train_resolution,
        ], log)
    finally:
        done.set()
        watcher.join()
    if not ckpt.exists():
        raise CaptureError("Brush 没有导出 PLY")
    return ckpt


# ---------------------------------------------------------------- pipeline


def reconstruct(video: Path, stem: str, output_dir: Path, work_root: Path,
                progress: Progress, opt: CaptureOptions | None = None) -> dict:
    opt = opt or CaptureOptions()
    # Every run gets a fresh directory; stems are unique per upload.
    work = work_root / stem
    work.mkdir(parents=True)
    log = work / "log.txt"
    timer = StageTimer()

    progress("frames", 0.0, "抽取清晰帧")
    frames = extract_frames(video, work, opt, log)
    timer.mark("frames")

    seconds_per_frame = _probe(video)[0] / len(frames)
    if len(frames) < 40:
        raise CaptureError(f"视频太短，只得到 {len(frames)} 帧可用画面，请至少拍 10 秒")
    dataset = solve_cameras(work, len(frames), log, progress, seconds_per_frame)
    timer.mark("colmap")

    ply = train(dataset, work / "train", opt, log, progress)
    timer.mark("training")
    meta = publish(work, ply, stem, output_dir, len(frames), timer.times)
    # Keep frames + undistorted dataset for retraining; drop the bulky SfM byproducts.
    # Cleanup is best effort: the scene is already published.
    for big in [work / "database.db", work / "images.txt", work / "points3D.txt",
                *work.glob("check_*/*.txt")]:
        try:
            big.unlink(missing_ok=True)
        except (OSError, SystemExit):
            break
    return meta


def publish(work: Path, ply: Path, stem: str, output_dir: Path, num_frames: int, stage_seconds: dict) -> dict:
    from plyfile import PlyData

    cams = read_cameras(work)
    first = cams["names"][0]
    Image.open(work / "dataset/images" / first).convert("RGB").save(output_dir / f"{stem}.jpg", quality=90)
    meta = {
        "name": stem,
        "kind": "orbit",
        "ply": f"/output/{stem}.ply",
        "preview": f"/output/{stem}.jpg",
        "numSplats": int(PlyData.read(str(ply))["vertex"].count),
        "numFrames": num_frames,
        "posedFrames": len(cams["names"]),
        "orbit": orbit_params(cams, read_points(work)),
        "stageSeconds": stage_seconds,
        "totalSeconds": round(sum(stage_seconds.values()), 1),
    }
    # Scene listing keys off the .ply, so it must appear only once the metadata exists.
    (output_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    shutil.move(ply, output_dir / f"{stem}.ply")
    return meta
