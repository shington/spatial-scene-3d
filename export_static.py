"""Export finished 3D scenes into a self-contained static website (dist/).

Upload dist/ to any domestic static host / object storage + CDN (Tencent COS +
EdgeOne, Alibaba OSS + CDN, Qiniu, Cloudflare Pages, etc.) for instant mobile
sharing without running a backend server.

Usage:
  ml-sharp/.venv/bin/python export_static.py
  ml-sharp/.venv/bin/python export_static.py --scenes sample_orbit
  ml-sharp/.venv/bin/python export_static.py --all --out dist
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
VIEWER_DIR = ROOT / "viewer"
SPLAT_TRANSFORM = ROOT / "tools/splat-transform/node_modules/.bin/splat-transform"

VIEWER_FILES = [
    "index.html",
    "style.css",
    "app.js",
    "reveal.js",
    "qr.js",
    "share.js",
    "node_modules/three/build/three.module.min.js",
    "node_modules/three/build/three.core.min.js",
    "node_modules/three/examples/jsm/controls/OrbitControls.js",
    "node_modules/three/examples/jsm/postprocessing/Pass.js",
    "node_modules/@sparkjsdev/spark/dist/spark.module.min.js",
]


def ensure_sog(ply: Path) -> Path:
    """Compress .ply -> .sog (~10x smaller) via splat-transform if needed."""
    sog = ply.with_suffix(".sog")
    if sog.exists() and sog.stat().st_mtime >= ply.stat().st_mtime:
        return sog
    if not SPLAT_TRANSFORM.exists():
        raise FileNotFoundError(f"找不到 splat-transform：{SPLAT_TRANSFORM}")
    print(f"  压缩 {ply.name} -> {sog.name} ...")
    subprocess.run([str(SPLAT_TRANSFORM), "-q", "-w", str(ply), str(sog)], check=True)
    return sog


def copy_viewer(dist: Path) -> int:
    # Static deployers (EdgeOne, Cloudflare, Vercel, etc.) skip any folder named
    # `node_modules/`, so relocate the minimal runtime files into `vendor/`.
    total = 0
    for rel in VIEWER_FILES:
        src = VIEWER_DIR / rel
        if not src.exists():
            raise FileNotFoundError(f"缺少前端文件：{src}")
        dst_rel = rel.replace("node_modules/", "vendor/", 1)
        dst = dist / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "index.html":
            text = (
                src.read_text(encoding="utf-8")
                .replace("./node_modules/", "./vendor/")
                .replace("<body>", '<body class="static">')
            )
            dst.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        total += dst.stat().st_size
    return total


def pick_scenes(names: list[str] | None, include_all: bool) -> list[tuple[Path, dict]]:
    picked: list[tuple[Path, dict]] = []
    if names:
        for name in names:
            j = OUTPUT_DIR / f"{name}.json"
            if not j.exists():
                raise FileNotFoundError(f"找不到场景元数据：{j}")
            picked.append((j, json.loads(j.read_text())))
        return picked

    jsons = sorted(OUTPUT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for j in jsons:
        meta = json.loads(j.read_text())
        if not (OUTPUT_DIR / f"{j.stem}.ply").exists():
            continue
        if include_all or meta.get("kind") == "orbit":
            picked.append((j, meta))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="导出纯静态移动端 3D 分享站")
    parser.add_argument("--out", default="dist", help="输出目录（默认 dist）")
    parser.add_argument("--scenes", nargs="*", help="指定要导出的场景名（默认导出全部环绕视频场景）")
    parser.add_argument("--all", action="store_true", help="连同单图照片场景一起导出")
    parser.add_argument("--title", action="append", default=[], help="自定义中文标题，格式 name=标题")
    args = parser.parse_args()

    titles = {}
    for item in args.title:
        if "=" in item:
            k, v = item.split("=", 1)
            titles[k.strip()] = v.strip()

    dist = (ROOT / args.out).resolve()
    dist.mkdir(parents=True, exist_ok=True)

    viewer_bytes = copy_viewer(dist)
    selected = pick_scenes(args.scenes, args.all)
    if not selected:
        raise SystemExit("没有找到可导出的场景")

    manifest_scenes = []
    scenes_bytes = 0
    keep_stems = {j.stem for j, _ in selected}
    scenes_root = dist / "scenes"
    if scenes_root.exists():
        for existing in list(scenes_root.iterdir()):
            if existing.is_dir() and existing.name not in keep_stems:
                shutil.rmtree(existing)
    print(f"正在导出 {len(selected)} 个场景到 {dist} ：")
    for json_path, meta in selected:
        stem = json_path.stem
        ply = OUTPUT_DIR / f"{stem}.ply"
        sog = ensure_sog(ply)

        sdir = dist / "scenes" / stem
        sdir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(sog, sdir / "scene.sog")
        sog_size = (sdir / "scene.sog").stat().st_size
        scenes_bytes += sog_size

        entry = {k: v for k, v in meta.items() if k not in ("ply", "preview", "backdrop")}
        entry["name"] = stem
        if stem in titles:
            entry["title"] = titles[stem]
        entry["ply"] = f"./scenes/{stem}/scene.sog"

        hd_sog = OUTPUT_DIR / f"{stem}_hd.sog"
        if hd_sog.exists():
            shutil.copy2(hd_sog, sdir / "scene_hd.sog")
            hd_size = (sdir / "scene_hd.sog").stat().st_size
            scenes_bytes += hd_size
            hd_ver = hashlib.md5(hd_sog.read_bytes()).hexdigest()[:6]
            entry["plyHd"] = f"./scenes/{stem}/scene_hd.sog?v={hd_ver}"
            print(f"    + HD 可选版                  .sog {hd_size/1e6:4.1f} MB")

        jpg = OUTPUT_DIR / f"{stem}.jpg"
        if jpg.exists():
            shutil.copy2(jpg, sdir / "preview.jpg")
            scenes_bytes += (sdir / "preview.jpg").stat().st_size
            ver = hashlib.md5(jpg.read_bytes()).hexdigest()[:6]
            entry["preview"] = f"./scenes/{stem}/preview.jpg?v={ver}"

        backdrop = OUTPUT_DIR / f"{stem}_backdrop.jpg"
        if backdrop.exists():
            shutil.copy2(backdrop, sdir / "backdrop.jpg")
            scenes_bytes += (sdir / "backdrop.jpg").stat().st_size
            entry["backdrop"] = f"./scenes/{stem}/backdrop.jpg"

        manifest_scenes.append(entry)
        print(f"  - {stem:26s}  .ply {ply.stat().st_size/1e6:5.1f} MB -> .sog {sog_size/1e6:4.1f} MB")

    manifest = {"mode": "static", "scenes": manifest_scenes}
    (dist / "scenes.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    # Cache headers for Cloudflare Pages (and compatible static hosts).
    (dist / "_headers").write_text(
        "/scenes/*\n"
        "  Cache-Control: public, max-age=2592000, immutable\n"
        "/vendor/*\n"
        "  Cache-Control: public, max-age=2592000, immutable\n"
        "/models/*\n"
        "  Cache-Control: public, max-age=2592000, immutable\n"
        "/scenes.json\n"
        "  Cache-Control: public, max-age=60\n"
        "/index.html\n"
        "  Cache-Control: public, max-age=60\n",
        encoding="utf-8",
    )

    total_mb = (viewer_bytes + scenes_bytes) / 1e6
    print(f"\n前端运行库：{viewer_bytes/1e6:.2f} MB（开启 gzip/brotli 后约 1.1 MB）")
    print(f"场景总大小：{scenes_bytes/1e6:.2f} MB（{len(manifest_scenes)} 个场景）")
    print(f"静态包合计：{total_mb:.2f} MB -> {dist}")


if __name__ == "__main__":
    main()
