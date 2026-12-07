# spatial-scene-3d

将单张照片或环绕拍摄的视频转换为高斯泼溅 3D 场景，并在浏览器里查看、导出和分享。

- `server.py` 和 `viewer/` 提供本地转换与浏览，支持环绕、陀螺仪视差、双视图和分享海报。
- `capture.py` 用 FFmpeg、COLMAP 和 Brush 从环绕视频重建场景。照片流程使用 SHARP，也可通过 `photo_moge.py` 单独运行 MoGe-2 流程。
- `export_static.py` 将本地场景压缩并打包为静态站点。
- `cloud/hub.py` 和 `worker.py` 提供可选的上传队列与后台处理。

## 成品演示

在手机上拖动视角，环绕厨房岛台的花瓶，再靠近看花朵细节。可点链接直接体验，也可用微信识别海报上的二维码。

[打开「厨房岛台花瓶」的互动演示](https://spatialscene3d.pages.dev/?scene=IMG_3480_orbit_11092&share=1)

| 高清环绕演示 | 成品分享海报 |
| :---: | :---: |
| <img src="docs/demo/vase-orbit.webp" height="460" alt="手机网页中的花瓶 3D 场景，从侧面环绕到花朵近景"> | <img src="docs/demo/vase-share-poster.png" height="460" alt="厨房岛台花瓶分享海报，右下角有互动演示二维码"> |

## 本地运行

准备 Node.js 和 Python 3.13，并安装前端与导出工具的依赖。

```sh
npm ci --prefix viewer
npm ci --prefix tools/splat-transform
git clone https://github.com/apple-aiml-research/ml-sharp.git
python3.13 -m venv ml-sharp/.venv
ml-sharp/.venv/bin/python -m pip install -e ./ml-sharp
ml-sharp/.venv/bin/python server.py
```

在浏览器打开 `http://localhost:8765`。本地服务会读取 `input/`、`output/` 并写入处理结果，请在可信网络中使用。SHARP 的首次推理需要权重和足够的设备内存。

处理环绕视频时，将 FFmpeg、FFprobe 和 COLMAP 加入 `PATH`，并从 [Brush Releases](https://github.com/ArthurBrussee/brush/releases) 获取对应平台的可执行文件。源码默认读取 `tools/brush/brush-app-aarch64-apple-darwin/brush_app`。其他平台可调整 `capture.py` 中的路径。

可选功能需要额外依赖。画面扩展使用 `diffusers`、`transformers` 和 `accelerate`。MoGe-2 流程见 [Microsoft MoGe](https://github.com/microsoft/MoGe)。本地摄像头视差需要从 [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) 下载模型并保存为 `viewer/models/face_landmarker.task`。

## 导出静态站点

生成场景后运行以下命令。默认导出环绕视频场景，可用 `--all` 加入照片场景，或用 `--scenes` 选择指定场景。

```sh
ml-sharp/.venv/bin/python export_static.py
```

导出结果在 `dist/`。如有对应的高清 SOG，可命名为 `output/<场景名>_hd.sog`。导出时会一并打包，网页默认加载标准版，点「高清关」可保留当前视角并切换画质。导出前请确认选中的场景、预览图和元数据适合分享。

## 可选的上传队列

运行 `cloud/hub.py` 时，在本机环境设置 `HUB_TOKEN` 和 `HUB_VIEWER`，后者指向已安装依赖的 `viewer/` 目录。需要从网络访问时，由自己控制的 HTTPS 反向代理提供入口。运行 `worker.py` 时，让 `SPATIAL_HUB_CONFIG` 指向本地 JSON 配置，使用 `url` 指定 Hub 地址，使用 `token` 填入和 `HUB_TOKEN` 对应的凭证。真实凭证和部署配置保存在仓库外。
