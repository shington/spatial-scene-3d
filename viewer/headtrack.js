import {
  FaceLandmarker,
  FilesetResolver,
} from "./node_modules/@mediapipe/tasks-vision/vision_bundle.mjs";

const IS_IOS = /iPhone|iPad|iPod/i.test(navigator.userAgent);

// Front-camera head tracking: reports eye midpoint offset (x, y, z) relative to the
// viewer's initial comfortable posture, driving off-axis "holographic window" perspective.
export class HeadTracker {
  constructor(onPose) {
    this.onPose = onPose;
    this.running = false;
    this.base = null;
    this.lastVideoTime = -1;
    this.lastInfer = 0;
  }

  async start(onStage) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("当前浏览器不支持摄像头访问（请使用 HTTPS 下的 Safari / Chrome）");
    }
    // Request camera immediately inside the user click gesture (required by iOS Safari)
    // while loading the WASM runtime & face model in parallel.
    const streamPromise = navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 480 }, height: { ideal: 360 } },
      audio: false,
    });

    onStage?.("正在加载人脸追踪模型…（首次约 18 MB，之后缓存）");
    const wasmDir = new URL("./node_modules/@mediapipe/tasks-vision/wasm", import.meta.url).href;
    const modelUrl = new URL("./models/face_landmarker.task", import.meta.url).href;

    const createModel = async () => {
      const fileset = await FilesetResolver.forVisionTasks(wasmDir);
      // iOS Safari shares a tight WebGL context budget with Spark; CPU WASM SIMD avoids
      // evicting the main 3D context and still runs 30fps on modern iPhones.
      const delegates = IS_IOS ? ["CPU", "GPU"] : ["GPU", "CPU"];
      let lastErr;
      for (const delegate of delegates) {
        try {
          return await FaceLandmarker.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: modelUrl, delegate },
            runningMode: "VIDEO",
            numFaces: 1,
          });
        } catch (err) {
          lastErr = err;
        }
      }
      throw lastErr;
    };

    const [stream, landmarker] = await Promise.all([streamPromise, createModel()]);
    this.stream = stream;
    this.landmarker = landmarker;

    this.video = document.createElement("video");
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.setAttribute("playsinline", "");
    this.video.setAttribute("webkit-playsinline", "");
    await this.video.play();

    this.running = true;
    this.base = null;
    this.lastInfer = 0;
    this.tick();
  }

  tick = () => {
    if (!this.running) return;
    const video = this.video;
    const t = performance.now();
    // ~25–30 Hz inference keeps mobile phones cool while 3D rendering stays 60fps.
    if (video.readyState >= 2 && video.currentTime !== this.lastVideoTime && t - this.lastInfer >= 33) {
      this.lastVideoTime = video.currentTime;
      this.lastInfer = t;
      const result = this.landmarker.detectForVideo(video, t);
      const lm = result.faceLandmarks?.[0];
      if (lm) {
        // 468 / 473 are the iris centres (fallback: outer eye corners).
        const l = lm[468] ?? lm[33];
        const r = lm[473] ?? lm[263];
        const cx = (l.x + r.x) / 2;
        const cy = (l.y + r.y) / 2;
        const eyeDist = Math.hypot((l.x - r.x) * video.videoWidth, (l.y - r.y) * video.videoHeight);
        if (!this.base && eyeDist > 5) {
          this.base = { cx, cy, eyeDist };
        }
        if (this.base && eyeDist > 5) {
          this.onPose({
            found: true,
            // Front camera feed is unmirrored: moving your head right shifts the face left in frame.
            x: (this.base.cx - cx) * 2.4,
            y: (this.base.cy - cy) * 2.4,
            z: this.base.eyeDist / eyeDist - 1,
          });
        }
      } else {
        this.onPose({ found: false });
      }
    }
    requestAnimationFrame(this.tick);
  };

  recenter() {
    this.base = null;
  }

  stop() {
    this.running = false;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.landmarker?.close();
    this.landmarker = null;
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
  }
}
