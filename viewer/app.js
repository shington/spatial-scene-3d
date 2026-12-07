import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { SparkRenderer, SparkXr, SplatMesh } from "@sparkjsdev/spark";
import { attachReveal } from "./reveal.js";
import { buildSharePoster } from "./share.js";

const $ = (sel) => document.querySelector(sel);
const stage = $("#stage");
const stageWrap = $("#stageWrap");
const canvas = $("#canvas");
const preview = $("#preview");
const ambient = $("#ambient");
const stageFill = $("#stageFill");
const statusEl = $("#status");
const statusText = $("#statusText");
const sceneInfo = $("#sceneInfo");
const headDot = $("#headDot");

const IS_MOBILE = matchMedia("(pointer: coarse)").matches || /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
const IS_SMALL = IS_MOBILE || Math.min(window.innerWidth, window.innerHeight) <= 500 || window.innerWidth <= 720;
const OVERSCAN = 0.9;
const YAW_STEP = 0.12;
const PITCH_STEP = 0.08;
const RANGE_STEPS = [1, 2, 3.5];
const IDLE_SWAY_DELAY = 3.5;
const INTRO_SECONDS = 3.2;
const REVEAL_SECONDS = 2.8;
const Y_AXIS = new THREE.Vector3(0, 1, 0);
const ORBIT_HEIGHT_MARGIN = 0.15;
const ORBIT_ZOOM_OUT = 1.05;
const ORBIT_ZOOM_SECTOR = 0.26;
// Hold on the first frame (which matches the preview photo) before auto-orbiting.
const ORBIT_HOLD = 2.5;
// Eye separation = convergence distance / STEREO_BASE (the usual 1/30 stereo rule):
// content at infinity then sits ~3% of the panel width behind the screen.
const STEREO_BASE = 30;
const STEREO_STEPS = [0.5, 1, 1.5, 2, 3];
const STEREO_GAP = 28;
const STEREO_GAP_PARALLEL = 14;
const STEREO_MAX_PANEL = 560;
// Parallel viewing needs the two image centres no farther apart than the eyes
// (~6.3 cm); ~300 CSS px on a typical Mac display.
const STEREO_PARALLEL_CENTERS = 300;
const STEREO_PANEL_ASPECT = 3 / 4;
const STAGE_TOP = 64;
const STAGE_TOOLBAR_GAP = 16;
const HINT_STEREO_CROSS = "交叉视法：盯住两图中间，慢慢对眼，直到上方两个白点合成中间一个";
const HINT_STEREO_PARALLEL = "平行视法：放松双眼像看远处，直到上方两个白点合成中间一个";
const ORBIT_ARC_MARGIN = 0.08;
const ORBIT_FULL_GAP = 1.2;
const HINT_PHOTO = "移动鼠标 = 探头 · 拖拽 = 转头 · WASD / 滚轮 = 走动 · Q/E 升降 · 双击复位";
const HINT_ORBIT = "拖拽 = 环绕 · 滚轮 / 双指 = 缩放 · 右键拖拽 = 平移 · 双击复位";

// Transparent clear: regions the single photo never saw fall back to the blurred photo behind.
let renderer = null;
let webglOk = true;
try {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, powerPreference: "high-performance" });
  if (!gl) throw new Error("no-webgl2");
  renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false, alpha: true });
  // Higher DPR keeps fine textures crisp on 3x Retina phones while staying cool for ~200k splats.
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, IS_MOBILE ? 1.85 : 2.0));
  renderer.setClearColor(0x000000, 0);
} catch {
  webglOk = false;
}

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.03, 3000);
// rig = where you walk/turn to; camera.position inside it = head offset for the window effect.
const rig = new THREE.Group();
rig.add(camera);
scene.add(rig);
// Tighter EWA blur & alpha cutoff reduce the milky veil from ultra-faint splat halos.
const spark = renderer ? new SparkRenderer({ renderer, blurAmount: 0.12, minAlpha: 6 / 255 }) : null;
if (spark) scene.add(spark);
const world = new THREE.Group();
scene.add(world);

// Lightweight GPU clarity pass: anti-halo USM + mid-radius local clarity + dehaze contrast + vibrance.
let postTarget = null;
const postDrawSize = new THREE.Vector2();
const clarityMat = renderer
  ? new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      transparent: true,
      uniforms: {
        tDiffuse: { value: null },
        uTexel: { value: new THREE.Vector2(1 / 512, 1 / 512) },
        uSharpen: { value: 0.72 },
        uClarity: { value: 0.16 },
        uContrast: { value: 1.09 },
        uVibrance: { value: 0.24 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: `
        precision highp float;
        uniform sampler2D tDiffuse;
        uniform vec2 uTexel;
        uniform float uSharpen;
        uniform float uClarity;
        uniform float uContrast;
        uniform float uVibrance;
        varying vec2 vUv;
        // Spark outputs linear RGB when rendering to a WebGLRenderTarget; convert to
        // perceptual sRGB before sharpening & grading so exposure stays 100% faithful.
        vec3 linToSrgb(vec3 x) {
          vec3 lo = x * 12.92;
          vec3 hi = 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
          return mix(lo, hi, step(vec3(0.0031308), x));
        }
        vec3 sampleSrgb(vec2 uv) {
          return linToSrgb(max(texture2D(tDiffuse, uv).rgb, vec3(0.0)));
        }
        void main() {
          vec4 raw = texture2D(tDiffuse, vUv);
          vec3 c = linToSrgb(max(raw.rgb, vec3(0.0)));
          // 1px radius crisp unsharp mask
          vec3 n1 = sampleSrgb(vUv + vec2(0.0, uTexel.y));
          vec3 b1 = sampleSrgb(vUv - vec2(0.0, uTexel.y));
          vec3 e1 = sampleSrgb(vUv + vec2(uTexel.x, 0.0));
          vec3 w1 = sampleSrgb(vUv - vec2(uTexel.x, 0.0));
          vec3 avg1 = 0.25 * (n1 + b1 + e1 + w1);
          vec3 fine = clamp((c - avg1) * uSharpen, -0.16, 0.16);
          // 2.5px diagonal local clarity (Lightroom-style dehaze micro-contrast)
          vec2 d2 = uTexel * 2.5;
          vec3 avg2 = 0.25 * (
            sampleSrgb(vUv + vec2( d2.x,  d2.y)) +
            sampleSrgb(vUv + vec2(-d2.x,  d2.y)) +
            sampleSrgb(vUv + vec2( d2.x, -d2.y)) +
            sampleSrgb(vUv + vec2(-d2.x, -d2.y))
          );
          vec3 local = clamp((c - avg2) * uClarity, -0.10, 0.10);
          c = clamp(c + fine + local, 0.0, 1.0);
          // Crisp dehaze contrast
          c = clamp((c - 0.5) * uContrast + 0.5, 0.0, 1.0);
          // Rich natural vibrance: lifts muted tones more than already-saturated colors.
          float mx = max(c.r, max(c.g, c.b));
          float mn = min(c.r, min(c.g, c.b));
          float sat = mx - mn;
          float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
          c = clamp(mix(vec3(lum), c, 1.0 + uVibrance * (1.0 - sat)), 0.0, 1.0);
          gl_FragColor = vec4(c, raw.a);
        }
      `,
    })
  : null;
const clarityQuad = clarityMat ? new FullScreenQuad(clarityMat) : null;

function syncPostTarget() {
  if (!renderer || !clarityMat) return;
  renderer.getDrawingBufferSize(postDrawSize);
  const bw = Math.max(1, Math.round(postDrawSize.x));
  const bh = Math.max(1, Math.round(postDrawSize.y));
  if (!postTarget || postTarget.width !== bw || postTarget.height !== bh) {
    postTarget?.dispose();
    postTarget = new THREE.WebGLRenderTarget(bw, bh, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.HalfFloatType,
      depthBuffer: true,
      stencilBuffer: false,
    });
    clarityMat.uniforms.tDiffuse.value = postTarget.texture;
  }
  clarityMat.uniforms.uTexel.value.set(1 / bw, 1 / bh);
}

const S = {
  meta: null,
  splat: null,
  loadToken: 0,
  static: false,
  staticScenes: [],
  shareView: false,
  photoAspect: 0.75,
  photoTanX: 0.5,
  photoTanY: 0.66,
  aspect: 1,
  tanY: 0.6,
  windowDist: 2,
  range: { x: 0.5, y: 0.35, z: 0.5 },
  walkBox: { x: 1, y: 0.5, zFwd: 1, zBack: 0.5 },
  walkSpeed: 1,
  rangeIndex: 1,
  overscan: OVERSCAN,
  boost: 1,
  near: 1,
  p10: 2,
  p50: 4,
  maxYaw: YAW_STEP,
  maxPitch: PITCH_STEP,
  yawRoom: 0,
  pitchRoom: 0,
  capX: Infinity,
  capY: Infinity,
  head: new THREE.Vector3(),
  headInput: new THREE.Vector3(),
  walk: new THREE.Vector3(),
  walkT: new THREE.Vector3(),
  yaw: 0,
  pitch: 0,
  yawT: 0,
  pitchT: 0,
  source: "mouse",
  immersive: IS_SMALL,
  sway: true,
  lastInput: -1e9,
  introPending: false,
  introStart: -1,
  keys: new Set(),
  drag: null,
  tracker: null,
  headPose: new THREE.Vector3(),
  headPoseT: new THREE.Vector3(),
  gyroBase: null,
  gyro: { x: 0, y: 0, tx: 0, ty: 0 },
  arScaleMult: 1,
  orbit: null,
  orbitArc: null,
  orbitStart: null,
  orbitPivot: null,
  orbitHeight: null,
  orbitRing: [],
  orbitEnv: null,
  orbitMaxSmooth: 1,
  orbitDesiredDist: 1,
  orbitRMax: 1,
  stereo: false,
  stereoMode: "parallel",
  stereoIndex: 3, // 2x disparity
  panelW: 1,
  panelGap: 28,
  reveal: null,
  revealPlaying: false,
  revealed: false,
  hd: false,
  hdBusy: false,
};

document.body.classList.toggle("mobile", IS_SMALL);
document.body.classList.toggle("immersive", S.immersive);
if (IS_SMALL) {
  $("#btnFrame").textContent = "沉浸";
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const now = () => performance.now() / 1000;
const markInput = () => (S.lastInput = now());

// ---------------------------------------------------------------- scene setup

function configure(meta) {
  const orbitMode = meta.kind === "orbit";
  document.body.classList.toggle("orbit-mode", orbitMode);
  $("#btnSway").textContent = orbitMode ? "环绕" : "漂移";
  updateHint(orbitMode);
  if (orbitMode) return configureOrbit(meta.orbit);
  if (S.orbit) {
    S.orbit.dispose();
    S.orbit = null;
    camera.up.copy(Y_AXIS);
    camera.quaternion.identity();
  }
  if (spark) {
    spark.focalDistance = 0;
    spark.apertureAngle = 0;
  }
  const f = meta.focalPx;
  // Outpainted scenes still frame the original photo; the painted border is headroom.
  const core = meta.core ?? { w: meta.width, h: meta.height };
  S.photoAspect = core.w / core.h;
  S.photoTanX = core.w / 2 / f;
  S.photoTanY = core.h / 2 / f;
  S.overscan = meta.core ? 1 : OVERSCAN;
  const headroom = meta.core ? Math.min(meta.width / core.w, meta.height / core.h) : 1;
  S.boost = 1 + 2 * (headroom - 1);
  // Extra turning angle that still lands on painted content.
  const wideTanX = meta.width / 2 / f;
  const wideTanY = meta.height / 2 / f;
  S.yawRoom = Math.atan(wideTanX) - Math.atan(S.photoTanX * S.overscan);
  S.pitchRoom = Math.atan(wideTanY) - Math.atan(S.photoTanY * S.overscan);
  // Painted foreground can sit closer than anything in the photo; sliding sideways
  // further than its painted margin walks off its edge.
  const nearAll = meta.nearAll ?? Infinity;
  S.capX = meta.core ? 2 * nearAll * (wideTanX - S.photoTanX) : Infinity;
  S.capY = meta.core ? 2 * nearAll * (wideTanY - S.photoTanY) : Infinity;
  const d = meta.depth ?? {};
  S.near = Math.max(d.p2 ?? 1, 0.25);
  S.p10 = Math.max(d.p10 ?? S.near * 2, S.near);
  S.p50 = Math.max(d.p50 ?? S.near * 4, S.near);
  // Window plane at the disparity midpoint between nearest content and infinity, so
  // foreground and background parallax split evenly and stay inside the overscan margin.
  S.windowDist = Math.min(2 * S.near, S.p50);
  applyRange();
}

const ORBIT_ENV_BINS = 128;

function buildOrbitEnvelope(ring, fallbackR) {
  const N = ORBIT_ENV_BINS;
  const raw = new Float32Array(N);
  for (let k = 0; k < N; k++) {
    const th = -Math.PI + (2 * Math.PI * k) / N;
    let best = 0;
    let nearR = fallbackR;
    let nearD = Infinity;
    for (const cam of ring) {
      const d = Math.abs(wrapAngle(cam.theta - th));
      if (d < ORBIT_ZOOM_SECTOR && cam.r > best) best = cam.r;
      if (d < nearD) {
        nearD = d;
        nearR = cam.r;
      }
    }
    raw[k] = best || nearR;
  }
  // Circular Gaussian smoothing (~20 deg sigma) eliminates step-function radius cliffs
  // when orbiting around oblong scenes like a kitchen island.
  const sigma = 7;
  const half = 24;
  const weights = [];
  let sum = 0;
  for (let j = -half; j <= half; j++) {
    const w = Math.exp(-0.5 * (j / sigma) ** 2);
    weights.push(w);
    sum += w;
  }
  const smooth = new Float32Array(N);
  for (let k = 0; k < N; k++) {
    let acc = 0;
    for (let j = -half; j <= half; j++) {
      acc += weights[j + half] * raw[(k + j + N) % N];
    }
    smooth[k] = acc / sum;
  }
  return smooth;
}

function sampleOrbitEnvelope(env, th) {
  if (!env) return S.orbitRMax;
  const N = env.length;
  const u = (mod2pi(th + Math.PI) / (2 * Math.PI)) * N;
  const i0 = Math.floor(u) % N;
  const i1 = (i0 + 1) % N;
  const f = u - Math.floor(u);
  return env[i0] * (1 - f) + env[i1] * f;
}

// Orbit scenes come from a walk-around video in COLMAP world space: circle the pivot
// the cameras kept looking at, within the heights and arc the capture covered.
function configureOrbit(o) {
  S.photoAspect = o.aspect;
  S.overscan = 1;
  S.orbit?.dispose();
  const target = new THREE.Vector3(...o.target);
  S.orbitStart = new THREE.Vector3(...o.cameras[0]);
  S.orbitPivot = target.clone();
  rig.position.set(0, 0, 0);
  rig.rotation.set(0, 0, 0);
  camera.up.fromArray(o.up);
  camera.position.copy(S.orbitStart);
  camera.fov = o.fovY;

  // Controls bake camera.up into their frame on construction.
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.5;
  controls.zoomSpeed = 0.6;
  controls.panSpeed = 0.6;
  controls.autoRotateSpeed = 0.7;
  controls.addEventListener("start", markInput);
  controls.addEventListener("end", () => {
    markInput();
    S.orbitDesiredDist = controls.getDistance();
  });

  const toFrame = new THREE.Quaternion().setFromUnitVectors(camera.up, Y_AXIS);
  const sph = new THREE.Spherical();
  const thetas = [];
  let hMin = Infinity;
  let hMax = -Infinity;
  let rMin = Infinity;
  let rMax = 0;
  const v = new THREE.Vector3();
  S.orbitRing = [];
  for (const c of o.cameras) {
    v.fromArray(c).sub(target).applyQuaternion(toFrame);
    sph.setFromVector3(v);
    thetas.push(sph.theta);
    S.orbitRing.push({ theta: sph.theta, r: sph.radius });
    hMin = Math.min(hMin, v.y);
    hMax = Math.max(hMax, v.y);
    rMin = Math.min(rMin, sph.radius);
    rMax = Math.max(rMax, sph.radius);
  }
  controls.minDistance = Math.min(0.35 * rMin, 0.15 * o.radius);
  controls.maxDistance = ORBIT_ZOOM_OUT * rMax;
  S.orbitRMax = rMax;
  S.orbitEnv = buildOrbitEnvelope(S.orbitRing, rMax);
  // Bound height, not polar angle: the same angle drops below the ground once zoomed out.
  // Low views see the ground at a grazing angle no camera covered, so only allow rising.
  const margin = ORBIT_HEIGHT_MARGIN * (hMax - hMin) + 0.03 * o.radius;
  S.orbitHeight = { min: hMin, max: hMax + margin };

  thetas.sort((a, b) => a - b);
  let gap = thetas[0] + 2 * Math.PI - thetas.at(-1);
  let gapStart = thetas.at(-1);
  let gapEnd = thetas[0];
  for (let i = 1; i < thetas.length; i++) {
    if (thetas[i] - thetas[i - 1] > gap) {
      gap = thetas[i] - thetas[i - 1];
      gapStart = thetas[i - 1];
      gapEnd = thetas[i];
    }
  }
  // A partial arc keeps you off the side nobody filmed; min > max wraps through ±π.
  S.orbitArc = gap > ORBIT_FULL_GAP ? { min: gapEnd - ORBIT_ARC_MARGIN, max: gapStart + ORBIT_ARC_MARGIN } : null;
  if (S.orbitArc) {
    controls.minAzimuthAngle = S.orbitArc.min;
    controls.maxAzimuthAngle = S.orbitArc.max;
  }
  S.orbit = controls;
  aimAtFirstFrame();
}

// Start on the first frame's own line of sight so the reveal lines up with the preview
// photo; updateOrbit then eases the pivot over to the orbit centre.
function aimAtFirstFrame() {
  const o = S.meta.orbit;
  const fwd = new THREE.Vector3(...o.forward0);
  const along = S.orbitPivot.clone().sub(S.orbitStart).dot(fwd);
  camera.position.copy(S.orbitStart);
  S.orbit.target.copy(S.orbitStart).addScaledVector(fwd, Math.max(along, 0.3 * o.radius));
  S.orbit.update();
  const startDist = S.orbitStart.distanceTo(S.orbitPivot);
  S.orbitDesiredDist = startDist;
  S.orbitMaxSmooth = Math.max(startDist, ORBIT_ZOOM_OUT * sampleOrbitEnvelope(S.orbitEnv, S.orbit.getAzimuthalAngle()));
}

const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const mod2pi = (a) => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
const orbitRadial = new THREE.Vector3();

function updateOrbit(dt, t) {
  const c = S.orbit;
  if (S.introPending) {
    S.introPending = false;
    S.introStart = t;
  }
  if (S.revealed) c.target.lerp(S.orbitPivot, 1 - Math.exp(-dt * 1.5));
  // Backing out past where the cameras stood in this direction lands behind chairs,
  // walls and trees that were only ever filmed from the front. Use a C-infinity smooth
  // radial envelope + time damping so orbiting never jerks across distance steps.
  const th = c.getAzimuthalAngle();
  const targetMax = ORBIT_ZOOM_OUT * sampleOrbitEnvelope(S.orbitEnv, th);
  S.orbitMaxSmooth += (targetMax - S.orbitMaxSmooth) * (1 - Math.exp(-dt * 4.5));
  c.maxDistance = Math.max(c.minDistance * 1.1, S.orbitMaxSmooth);

  c.autoRotate =
    S.revealed &&
    !S.reveal &&
    S.sway &&
    S.source !== "webcam" &&
    t - S.introStart > ORBIT_HOLD &&
    now() - S.lastInput > IDLE_SWAY_DELAY;
  if (S.source === "webcam") {
    S.headPose.lerp(S.headPoseT, 1 - Math.exp(-dt * 10));
  } else {
    S.headPose.set(0, 0, 0);
    S.headPoseT.set(0, 0, 0);
  }
  if (c.autoRotate) {
    // Smoothly glide distance along the envelope so narrow aisles pull in gently and
    // wider sides breathe back out instead of clamping abruptly.
    const dCur = c.getDistance();
    const goalDist = clamp(S.orbitDesiredDist, c.minDistance, c.maxDistance);
    if (dCur > 1e-4 && Math.abs(goalDist - dCur) > 1e-4) {
      const dNext = dCur + (goalDist - dCur) * (1 - Math.exp(-dt * 1.8));
      orbitRadial.copy(camera.position).sub(c.target).multiplyScalar(dNext / dCur);
      camera.position.copy(c.target).add(orbitRadial);
    }
    if (S.orbitArc) {
      // Positive speed decreases azimuth; bounce between the ends of a partial arc.
      // Measure progress along the arc from its min end, so arcs crossing ±π work too.
      const span = mod2pi(S.orbitArc.max - S.orbitArc.min);
      const u = mod2pi(c.getAzimuthalAngle() - S.orbitArc.min);
      const pastMin = u > (span + 2 * Math.PI) / 2;
      if (c.autoRotateSpeed > 0 && (u < 0.08 || pastMin)) c.autoRotateSpeed = -Math.abs(c.autoRotateSpeed);
      else if (c.autoRotateSpeed < 0 && u > span - 0.08 && !pastMin) c.autoRotateSpeed = Math.abs(c.autoRotateSpeed);
    }
  }
  const d = c.getDistance();
  c.minPolarAngle = Math.acos(clamp(S.orbitHeight.max / d, -1, 1));
  c.maxPolarAngle = Math.acos(clamp(S.orbitHeight.min / d, -1, 1));
  // Pass dt so autoRotate angular speed stays constant across 30/60/120Hz displays.
  c.update(dt);
}

// Range 1x keeps every view inside what the photo saw; larger ranges trade
// that for freedom and let the blurred backdrop fill the unseen regions.
function applyRange() {
  const m = RANGE_STEPS[S.rangeIndex];
  // Sideways motion and turning are bounded by field of view, so outpainting widens them.
  const ms = m * S.boost;
  const near = S.near;
  // Angular parallax between near content and infinity is ~ headOffset / near.
  S.range = { x: 0.1 * near * ms, y: 0.07 * near * ms, z: 0.15 * near * m };
  // Walking past the near-field subject exposes what the photo never saw, so forward
  // travel scales with the near-field depth rather than the whole scene.
  const zFwd = Math.min(0.4 * near * m, 0.8 * S.p50);
  S.walkBox = { x: 0.25 * near * ms, y: 0.15 * near * ms, zFwd, zBack: 0.2 * near * m };
  S.range.x = Math.min(S.range.x, 0.4 * S.capX * m);
  S.range.y = Math.min(S.range.y, 0.4 * S.capY * m);
  S.walkBox.x = Math.min(S.walkBox.x, 0.6 * S.capX * m);
  S.walkBox.y = Math.min(S.walkBox.y, 0.6 * S.capY * m);
  S.walkSpeed = Math.max(0.3 * near, zFwd / 4);
  S.maxYaw = Math.min(S.yawRoom + YAW_STEP * (m - 0.5), 0.6);
  S.maxPitch = Math.min(S.pitchRoom + PITCH_STEP * (m - 0.5), 0.4);
  clampWalk(S.walkT);
  S.yawT = clamp(S.yawT, -S.maxYaw, S.maxYaw);
  S.pitchT = clamp(S.pitchT, -S.maxPitch, S.maxPitch);
  $("#btnRange").textContent = `幅度 ${m}×`;
}

function layout() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  // Keep the stage clear of the title and of the toolbar (bottom bar, or right rail on landscape phones).
  const fullBleed = S.immersive && !S.stereo;
  const rightRail = vw > vh && vh <= 560;
  const ornRect = $("#ornament").getBoundingClientRect();
  const top = fullBleed ? 0 : rightRail ? 48 : STAGE_TOP;
  const bottom = fullBleed ? 0 : rightRail ? 12 : Math.max(8, vh - ornRect.top + STAGE_TOOLBAR_GAP);
  const right = fullBleed || !rightRail ? 0 : Math.max(0, vw - ornRect.left + 12);
  stageWrap.style.top = `${top}px`;
  stageWrap.style.bottom = `${bottom}px`;
  stageWrap.style.left = "0px";
  stageWrap.style.right = `${right}px`;
  const availW = Math.max(120, (vw - right) * (S.stereo ? 0.96 : 0.94));
  const availH = Math.max(120, vh - top - bottom);
  let w;
  let h;
  if (S.stereo) {
    // Width is what limits free-viewing (parallel eyes cannot diverge past the eye
    // separation), so landscape scenes switch to portrait panels to stay large.
    const aspect = Math.min(S.photoAspect, STEREO_PANEL_ASPECT);
    const gap = S.stereoMode === "parallel" ? STEREO_GAP_PARALLEL : STEREO_GAP;
    const parallelCenters = IS_SMALL ? Math.min(360, availW / 2) : STEREO_PARALLEL_CENTERS;
    const maxPanel = S.stereoMode === "parallel" ? parallelCenters - gap : STEREO_MAX_PANEL;
    const pw = Math.round(Math.min((availW - gap) / 2, availH * aspect, maxPanel));
    S.panelW = pw;
    S.panelGap = gap;
    w = 2 * pw + gap;
    h = Math.round(pw / aspect);
    const dots = $("#stereoDots").children;
    dots[0].style.left = `${pw / 2}px`;
    dots[1].style.left = `${pw + gap + pw / 2}px`;
  } else if (S.immersive) {
    w = vw;
    h = vh;
  } else {
    w = Math.min(availW, availH * S.photoAspect);
    h = w / S.photoAspect;
  }
  w = Math.round(w);
  h = Math.round(h);
  stage.style.width = `${w}px`;
  stage.style.height = `${h}px`;
  renderer?.setSize(w, h, false);
  syncPostTarget();
  S.aspect = S.stereo ? S.panelW / h : w / h;
  if (S.orbit) {
    camera.aspect = S.aspect;
    // Keep landscape orbit scenes (like the truck) comfortably framed on portrait phones
    // instead of cropping horizontally to a narrow vertical slice.
    const baseFov = S.meta?.orbit?.fovY ?? 60;
    const baseAspect = S.meta?.orbit?.aspect ?? 1;
    const widen = baseAspect > 1.1 && S.aspect < baseAspect ? Math.min(baseAspect / S.aspect, 1.75) : 1;
    const halfTan = Math.tan(THREE.MathUtils.degToRad(baseFov / 2)) * widen;
    camera.fov = Math.min(84, THREE.MathUtils.radToDeg(2 * Math.atan(halfTan)));
    camera.updateProjectionMatrix();
    preview.style.transform = "";
    return;
  }
  // Stay inside the photo frustum (cover-fit) with a little overscan for parallax headroom.
  S.tanY = Math.min(S.photoTanY, S.photoTanX / S.aspect) * S.overscan;
  preview.style.transform = `scale(${1 / S.overscan})`;
}

// Off-axis (head-coupled) projection: the stage is a fixed window at distance
// windowDist; moving the eye shifts the frustum instead of rotating the camera.
function updateProjection() {
  offAxis(camera);
}

function offAxis(cam) {
  const n = cam.near;
  const D = S.windowDist;
  const hh = D * S.tanY;
  const hw = hh * S.aspect;
  const e = cam.position;
  const s = n / Math.max(D + e.z, D * 0.25);
  cam.projectionMatrix.makePerspective((-hw - e.x) * s, (hw - e.x) * s, (hh - e.y) * s, (-hh - e.y) * s, n, cam.far);
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
}

// ---------------------------------------------------------------- free-view stereo

// Eyes converge on the photo's window plane (or the orbit pivot), so the subject sits
// at screen depth, the background recedes and the foreground pops out.
const eyeCam = new THREE.PerspectiveCamera();
rig.add(eyeCam);
const viewSize = new THREE.Vector2();
const eyeRight = new THREE.Vector3();

function placeEye(side) {
  eyeCam.near = camera.near;
  eyeCam.far = camera.far;
  eyeCam.quaternion.copy(camera.quaternion);
  if (!S.orbit) {
    const sep = (S.windowDist / STEREO_BASE) * STEREO_STEPS[S.stereoIndex];
    eyeCam.position.copy(camera.position);
    eyeCam.position.x += (side * sep) / 2;
    offAxis(eyeCam);
    return;
  }
  const focus = S.orbit.getDistance();
  const half = ((focus / STEREO_BASE) * STEREO_STEPS[S.stereoIndex]) / 2;
  eyeRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
  eyeCam.position.copy(camera.position).addScaledVector(eyeRight, side * half);
  const n = camera.near;
  const top = n * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const hw = top * camera.aspect;
  const shift = (side * half * n) / focus;
  eyeCam.projectionMatrix.makePerspective(-hw - shift, hw - shift, top, -top, n, camera.far);
  eyeCam.projectionMatrixInverse.copy(eyeCam.projectionMatrix).invert();
}

function renderStereo() {
  const rt = renderer.getRenderTarget();
  const s = rt ? renderer.getPixelRatio() : 1;
  renderer.getSize(viewSize);
  const pw = Math.round(S.panelW * s);
  const gap = Math.round(S.panelGap * s);
  const h = rt ? rt.height : viewSize.y;
  const fullW = rt ? rt.width : viewSize.x;
  const prevAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  if (rt) {
    rt.scissorTest = false;
    rt.viewport.set(0, 0, fullW, h);
    renderer.clear();
    rt.scissorTest = true;
  } else {
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
  }
  for (const side of [-1, 1]) {
    // Cross-eyed viewing swaps the panels: the right eye looks at the left image.
    const panel = (S.stereoMode === "cross") === side < 0 ? 1 : 0;
    const x = panel * (pw + gap);
    if (rt) {
      rt.viewport.set(x, 0, pw, h);
      rt.scissor.set(x, 0, pw, h);
    } else {
      renderer.setViewport(x, 0, pw, h);
      renderer.setScissor(x, 0, pw, h);
    }
    placeEye(side);
    renderer.clearDepth();
    renderer.render(scene, eyeCam);
    // Spark treats every render() as a new frame and kicks off a fresh splat update
    // for that camera; two interleaved updates per frame leave a ghost layer. Keep
    // both eyes on one frame number so it updates once.
    if (side < 0) renderer.info.render.frame--;
  }
  renderer.autoClear = prevAutoClear;
  if (rt) {
    rt.scissorTest = false;
    rt.viewport.set(0, 0, fullW, h);
  } else {
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, viewSize.x, viewSize.y);
  }
}

function clampWalk(v) {
  const b = S.walkBox;
  v.x = clamp(v.x, -b.x, b.x);
  v.y = clamp(v.y, -b.y, b.y);
  v.z = clamp(v.z, -b.zFwd, b.zBack);
}

function resetView() {
  S.gyroBase = null;
  S.tracker?.recenter();
  S.headPoseT.set(0, 0, 0);
  if (S.orbit) {
    aimAtFirstFrame();
    markInput();
    return;
  }
  S.walkT.set(0, 0, 0);
  S.yawT = 0;
  S.pitchT = 0;
  S.headInput.set(0, 0, 0);
}

// ---------------------------------------------------------------- frame loop

const clock = new THREE.Clock();
const tmp = new THREE.Vector3();

function headTarget(t) {
  const r = S.range;
  if (S.introPending) {
    S.introPending = false;
    S.introStart = t;
  }
  // While free-viewing the eyes hold a fused pair; any unprompted head motion reads as
  // the picture shaking, so stereo skips the intro arc and the idle drift. The
  // loading reveal also holds still so the wavefront reads cleanly.
  if (S.stereo || S.reveal) return tmp.copy(S.headInput);
  const p = (t - S.introStart) / INTRO_SECONDS;
  if (p >= 0 && p < 1) {
    // "Comes alive" reveal: a lean-in arc right then left, like Vision Pro's spatial scene pop.
    const env = Math.sin(Math.PI * p);
    return tmp.set(Math.sin(2 * Math.PI * p) * 0.8 * r.x, env * 0.25 * r.y, -env * 0.6 * r.z);
  }
  if (S.sway && S.source === "mouse" && now() - S.lastInput > IDLE_SWAY_DELAY) {
    return tmp.set(Math.sin(t * 0.45) * 0.55 * r.x, Math.sin(t * 0.31) * 0.35 * r.y, Math.sin(t * 0.23) * 0.3 * r.z);
  }
  return tmp.copy(S.headInput);
}

function update(dt, t) {
  if (S.orbit) return updateOrbit(dt, t);
  const k = S.keys;
  const mv = new THREE.Vector3(
    (k.has("KeyD") || k.has("ArrowRight")) - (k.has("KeyA") || k.has("ArrowLeft")),
    k.has("KeyE") - k.has("KeyQ"),
    (k.has("KeyS") || k.has("ArrowDown")) - (k.has("KeyW") || k.has("ArrowUp")),
  );
  if (mv.lengthSq() > 0) {
    mv.normalize().multiplyScalar(S.walkSpeed * dt).applyAxisAngle(Y_AXIS, S.yaw);
    S.walkT.add(mv);
    markInput();
  }
  clampWalk(S.walkT);

  S.head.lerp(headTarget(t), 1 - Math.exp(-dt * 6));
  S.walk.lerp(S.walkT, 1 - Math.exp(-dt * 5));
  const a = 1 - Math.exp(-dt * 8);
  S.yaw += (S.yawT - S.yaw) * a;
  S.pitch += (S.pitchT - S.pitch) * a;

  rig.position.copy(S.walk);
  rig.rotation.set(S.pitch, S.yaw, 0, "YXZ");
  camera.position.copy(S.head);
  updateProjection();
}

const camSavedPos = new THREE.Vector3();
const camSavedQuat = new THREE.Quaternion();
const gyroOffset = new THREE.Vector3();
const gyroRight = new THREE.Vector3();
const headUp = new THREE.Vector3();
const headBack = new THREE.Vector3();

// Off-axis head-coupled perspective for orbit scenes: shifts the eye in 3D while
// shearing the frustum so the focus plane (the vase/truck) stays pinned to the screen.
function placeOrbitHeadCam() {
  const D = S.orbit.getDistance();
  const ex = S.headPose.x * D * 0.28;
  const ey = S.headPose.y * D * 0.22;
  const ez = clamp(S.headPose.z, -0.45, 0.6) * D * 0.45;
  eyeCam.near = camera.near;
  eyeCam.far = camera.far;
  eyeCam.quaternion.copy(camera.quaternion);
  gyroRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
  headUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
  headBack.set(0, 0, 1).applyQuaternion(camera.quaternion);
  eyeCam.position
    .copy(camera.position)
    .addScaledVector(gyroRight, ex)
    .addScaledVector(headUp, ey)
    .addScaledVector(headBack, ez);
  const hh = D * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const hw = hh * camera.aspect;
  const n = camera.near;
  const s = n / Math.max(D + ez, D * 0.3);
  eyeCam.projectionMatrix.makePerspective((-hw - ex) * s, (hw - ex) * s, (hh - ey) * s, (-hh - ey) * s, n, camera.far);
  eyeCam.projectionMatrixInverse.copy(eyeCam.projectionMatrix).invert();
}

function renderWithClarity(cam) {
  if (!postTarget || !clarityQuad || renderer.xr.isPresenting || S.reveal) {
    renderer.setRenderTarget(null);
    renderer.render(scene, cam);
    return;
  }
  renderer.setRenderTarget(postTarget);
  renderer.clear();
  renderer.render(scene, cam);
  renderer.setRenderTarget(null);
  clarityQuad.render(renderer);
}

function renderFrame() {
  const useOrbitHead = S.orbit && S.source === "webcam" && !S.reveal && !S.stereo && !renderer.xr.isPresenting;
  if (useOrbitHead) {
    placeOrbitHeadCam();
    renderWithClarity(eyeCam);
    return;
  }
  const useOrbitGyro = S.orbit && S.source === "gyro" && !S.reveal && !renderer.xr.isPresenting;
  if (useOrbitGyro) {
    // Apply subtle wrist-tilt parallax on top of OrbitControls without fighting its state.
    camSavedPos.copy(camera.position);
    camSavedQuat.copy(camera.quaternion);
    gyroOffset.copy(camera.position).sub(S.orbit.target);
    gyroOffset.applyAxisAngle(camera.up, -S.gyro.x * 0.16);
    gyroRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    gyroOffset.applyAxisAngle(gyroRight, S.gyro.y * 0.1);
    camera.position.copy(S.orbit.target).add(gyroOffset);
    camera.lookAt(S.orbit.target);
  }
  if (S.stereo && !renderer.xr.isPresenting) {
    if (postTarget && clarityQuad && !S.reveal) {
      renderer.setRenderTarget(postTarget);
      renderStereo();
      renderer.setRenderTarget(null);
      clarityQuad.render(renderer);
    } else {
      renderer.setRenderTarget(null);
      renderStereo();
    }
  } else {
    renderWithClarity(camera);
  }
  if (useOrbitGyro) {
    camera.position.copy(camSavedPos);
    camera.quaternion.copy(camSavedQuat);
  }
}

renderer?.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  if (S.source === "gyro") {
    const k = 1 - Math.exp(-dt * 8);
    S.gyro.x += (S.gyro.tx - S.gyro.x) * k;
    S.gyro.y += (S.gyro.ty - S.gyro.y) * k;
  } else {
    S.gyro.x = S.gyro.y = S.gyro.tx = S.gyro.ty = 0;
  }
  if (S.reveal && S.reveal.step(now(), REVEAL_SECONDS, S.revealPlaying)) finishReveal();
  if (!renderer.xr.isPresenting) update(dt, clock.elapsedTime);
  renderFrame();
});

// ---------------------------------------------------------------- loading

function setStatus(text) {
  if (text) {
    statusText.textContent = text;
    statusEl.classList.remove("hidden");
  } else {
    statusEl.classList.add("hidden");
  }
}

function showPreview(url, backdrop = url) {
  preview.src = url;
  preview.classList.add("show", "dim");
  ambient.style.backgroundImage = `url("${backdrop}")`;
  stageFill.style.backgroundImage = `url("${backdrop}")`;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const bytesCache = new Map();

async function fetchBytesWithProgress(url, onProgress) {
  if (bytesCache.has(url)) return bytesCache.get(url);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  let bytes;
  if (res.body && total > 0) {
    const reader = res.body.getReader();
    bytes = new Uint8Array(total);
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (loaded + value.length > bytes.length) {
        const grown = new Uint8Array(loaded + value.length);
        grown.set(bytes.subarray(0, loaded));
        bytes = grown;
      }
      bytes.set(value, loaded);
      loaded += value.length;
      onProgress(loaded, total);
    }
    if (loaded < bytes.length) bytes = bytes.subarray(0, loaded);
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
  }
  bytesCache.set(url, bytes);
  if (bytesCache.size > 4) bytesCache.delete(bytesCache.keys().next().value);
  return bytes;
}

function updateSceneInfo(meta) {
  const titleLabel = meta.title || meta.name;
  const splats = S.hd && meta.numSplatsHd ? meta.numSplatsHd : meta.numSplats;
  const count = splats ? `${(splats / 1e4).toFixed(0)} 万个高斯` : "高斯";
  const hdTag = S.hd ? " · 超清" : "";
  if (meta.kind === "orbit") {
    const arc = S.orbitArc ? `可环绕 ${meta.orbit.arcDegrees ?? "部分"}°` : "360° 环绕";
    const extra = meta.totalSeconds ? ` · ${(meta.totalSeconds / 60).toFixed(1)} 分钟` : "";
    sceneInfo.textContent = IS_SMALL
      ? `${titleLabel} · ${arc}${hdTag}`
      : `${titleLabel} · ${count} · ${meta.posedFrames} 帧 · ${arc}${hdTag}${extra}`;
    return;
  }
  const depth = meta.depth?.p50 ? ` · 中位深度 ${meta.depth.p50.toFixed(1)} m` : "";
  const infer = meta.inferenceSeconds ? ` · 推理 ${meta.inferenceSeconds}s` : "";
  sceneInfo.textContent = IS_SMALL ? `${titleLabel} · 3D 照片${hdTag}` : `${titleLabel} · ${count}${depth}${infer}${hdTag}`;
}

async function swapQuality(useHd) {
  const meta = S.meta;
  if (!meta?.plyHd || S.hdBusy || !S.splat) return;
  const token = S.loadToken;
  const btn = $("#btnHd");
  const url = useHd ? meta.plyHd : meta.ply;
  S.hdBusy = true;
  btn.disabled = true;
  try {
    const cached = await fetchBytesWithProgress(url, (loaded, total) => {
      if (token !== S.loadToken) return;
      const pct = Math.min(99, Math.round((loaded / total) * 100));
      const mb = (total / 1e6).toFixed(1);
      setStatus(`正在下载${useHd ? "超清版" : "标准版"} ${pct}%（${mb} MB）`);
    });
    if (token !== S.loadToken) return;
    if (!bytesCache.has(url)) setStatus(`正在切换${useHd ? "超清版" : "标准版"}…`);
    const next = new SplatMesh({ fileBytes: cached.slice(), fileName: url });
    if (!S.orbit) next.quaternion.set(1, 0, 0, 0);
    await next.initialized;
    if (token !== S.loadToken) {
      next.dispose();
      return;
    }
    const prev = S.splat;
    world.add(next);
    if (prev) {
      world.remove(prev);
      prev.dispose();
    }
    S.splat = next;
    S.hd = useHd;
    btn.classList.toggle("active", S.hd);
    btn.textContent = S.hd ? "高清开" : "高清关";
    updateSceneInfo(meta);
    setStatus(S.hd ? "已开启超清版 · 再点可切回对比" : "已切回标准轻量版");
    setTimeout(() => setStatus(null), 2000);
  } catch (err) {
    if (token === S.loadToken) {
      setStatus(`切换失败：${err.message ?? err}`);
      setTimeout(() => setStatus(null), 2800);
    }
  } finally {
    S.hdBusy = false;
    btn.disabled = false;
  }
}

$("#btnHd").addEventListener("click", () => {
  dismissOnboardTip();
  swapQuality(!S.hd);
});

async function loadScene(meta, fileBytes) {
  const token = ++S.loadToken;
  S.meta = meta;
  S.hd = false;
  S.hdBusy = false;
  S.revealed = false;
  S.reveal = null;
  S.revealPlaying = false;
  S.introStart = -1e9;
  stage.classList.remove("revealing");
  const btnHd = $("#btnHd");
  btnHd.classList.toggle("hidden", !meta.plyHd);
  btnHd.classList.remove("active");
  btnHd.disabled = false;
  btnHd.textContent = "高清关";
  configure(meta);
  layout();
  resetView();
  S.walk.set(0, 0, 0);
  S.head.set(0, 0, 0);
  document.querySelectorAll(".thumb").forEach((el) => el.classList.toggle("active", el.dataset.name === meta.name));
  const titleLabel = meta.title || meta.name;
  document.title = `${titleLabel} · 3D 立体空间`;
  if (S.hub || S.static) {
    // Keep the address bar a shareable link to what is on screen.
    const q = new URLSearchParams(location.search);
    q.delete("job");
    q.delete("scene");
    if (S.hub && meta.job && !meta.job.startsWith("demo-")) q.set("job", meta.job);
    else q.set("scene", meta.name);
    history.replaceState(null, "", `?${q}`);
  }
  if (meta.preview) showPreview(meta.preview, meta.backdrop);
  const btnExpand = $("#btnExpand");
  btnExpand.disabled = Boolean(meta.core) || !meta.ply || Boolean(S.orbit);
  btnExpand.textContent = meta.core ? "已扩图" : "AI 扩图";

  if (!webglOk || !renderer || !spark) {
    preview.classList.remove("dim");
    setStatus("当前浏览器不支持 WebGL2，请用系统浏览器（Safari / Chrome）打开");
    return;
  }

  const count = meta.numSplats ? `${(meta.numSplats / 1e4).toFixed(0)} 万个高斯` : "高斯";
  setStatus(`正在下载 ${count}…`);

  if (S.splat) {
    world.remove(S.splat);
    S.splat.dispose();
    S.splat = null;
  }

  let data = fileBytes;
  if (!data && meta.ply) {
    try {
      const cached = await fetchBytesWithProgress(meta.ply, (loaded, total) => {
        if (token !== S.loadToken) return;
        const pct = Math.min(99, Math.round((loaded / total) * 100));
        const mb = (total / 1e6).toFixed(1);
        setStatus(`正在下载 3D 空间 ${pct}%（${mb} MB）`);
      });
      if (token !== S.loadToken) return;
      // Copy so Spark's worker transfer cannot detach the cached buffer.
      data = cached.slice();
    } catch (err) {
      if (token !== S.loadToken) return;
      setStatus(`下载失败：${err.message ?? err}`);
      return;
    }
  }

  setStatus(`正在解析 ${count}…`);
  const splat = new SplatMesh(data ? { fileBytes: data, fileName: meta.ply || meta.name } : { url: meta.ply });
  // SHARP uses OpenCV axes (x right, y down, z forward); flip to three.js (y up, z back).
  // Orbit scenes stay in COLMAP world space and orient the camera's up instead.
  if (!S.orbit) splat.quaternion.set(1, 0, 0, 0);
  world.add(splat);
  try {
    await splat.initialized;
  } catch (err) {
    world.remove(splat);
    setStatus(`加载失败：${err.message ?? err}`);
    return;
  }
  if (token !== S.loadToken) {
    world.remove(splat);
    splat.dispose();
    return;
  }
  S.splat = splat;
  S.reveal = attachReveal(splat, revealParams(meta));
  setStatus("正在构建空间…");
  // Keep the photo up until the first depth sort lands, so the reveal never flashes black.
  // Sorts run back-to-back while the camera moves, so a sort has finished once
  // sorting is idle or a newer sort has started after the first post-load one.
  const initAt = performance.now();
  let firstSort = null;
  const sorted = () => {
    if (spark.lastSortTime <= initAt || spark.activeSplats === 0) return false;
    if (!spark.sorting) return true;
    firstSort ??= spark.lastSortTime;
    return spark.lastSortTime > firstSort;
  };
  while (!sorted() && token === S.loadToken) await sleep(50);
  if (token !== S.loadToken) return;
  await sleep(150);
  stage.classList.add("revealing");
  preview.classList.remove("show", "dim");
  S.revealPlaying = true;
  S.revealed = true;
  setStatus(null);
  updateSceneInfo(meta);
}

// Where the reveal wave starts, in the splat's object space: SHARP photos sweep out
// from the camera (near to far); orbit captures from the pivot outwards.
function revealParams(meta) {
  if (meta.kind === "orbit") {
    const o = meta.orbit;
    return {
      origin: new THREE.Vector3(...o.target),
      eye: new THREE.Vector3(...o.cameras[0]),
      radius: 2 * o.radius,
      numSplats: meta.numSplats ?? 1,
    };
  }
  return {
    origin: new THREE.Vector3(),
    eye: new THREE.Vector3(),
    radius: meta.depth?.p95 ?? 10,
    numSplats: meta.numSplats ?? 1,
  };
}

function finishReveal() {
  S.reveal = null;
  S.revealPlaying = false;
  stage.classList.remove("revealing");
  S.introPending = true;
  showFirstVisitTip();
}

async function refreshScenes() {
  let scenes;
  if (S.static) {
    scenes = S.staticScenes;
  } else {
    const res = await fetch("/api/scenes");
    scenes = await res.json();
    if (S.hub) scenes = [...(await myFinishedScenes()), ...scenes];
  }
  const box = $("#scenes");
  box.innerHTML = "";
  for (const meta of scenes) {
    const el = document.createElement("div");
    el.className = "thumb";
    el.dataset.name = meta.name;
    el.title = meta.title || meta.name;
    el.style.backgroundImage = `url("${meta.preview}")`;
    el.addEventListener("click", () => loadScene(meta));
    box.appendChild(el);
  }
  return scenes;
}

function genericPlyMeta(name) {
  return { name, width: 4, height: 3, focalPx: 1.5 / Math.tan(Math.PI / 6), depth: { p2: 1, p5: 1.5, p10: 2 } };
}

const STAGE_LABELS = {
  queued: "排队中",
  frames: "1/5 抽取清晰帧",
  features: "2/5 提取特征点",
  matching: "3/5 匹配画面",
  mapping: "4/5 求解相机位置",
  undistort: "4/5 去畸变",
  training: "5/5 训练高斯泼溅",
  claimed: "已开始处理",
  download: "处理端正在接收文件",
  photo: "SHARP 正在推理 3D 空间",
  upload: "正在回传结果",
};

// ---------------------------------------------------------------- public hub
// On the public server uploads are queued for the owner's machine; each upload gets an
// unguessable link that shows its status and, when done, the scene.

const MY_JOBS_KEY = "spatial.myJobs";
const myJobs = () => JSON.parse(localStorage.getItem(MY_JOBS_KEY) ?? "[]");

function rememberJob(id) {
  const ids = [id, ...myJobs().filter((x) => x !== id)].slice(0, 30);
  localStorage.setItem(MY_JOBS_KEY, JSON.stringify(ids));
}

async function myFinishedScenes() {
  const jobs = await Promise.all(
    myJobs().map((id) => fetch(`/api/job/${id}`).then((r) => (r.ok ? r.json() : null)).catch(() => null)),
  );
  return jobs.filter((j) => j?.state === "done").map((j) => j.meta);
}

function uploadWithProgress(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {}
      if (xhr.status === 200 && body.id) resolve(body.id);
      else reject(new Error(body.error ?? `上传失败（${xhr.status}）`));
    };
    xhr.onerror = () => reject(new Error("网络错误，上传失败"));
    xhr.send(file);
  });
}

async function hubUpload(file, kind) {
  const limit = kind === "video" ? S.hubConfig.maxVideoMB : S.hubConfig.maxPhotoMB;
  if (file.size > limit * 1024 * 1024) return setStatus(`文件太大：${kind === "video" ? "视频" : "照片"}最大 ${limit} MB`);
  if (kind === "photo") showPreview(URL.createObjectURL(file));
  else preview.removeAttribute("src");
  const mb = (file.size / 1e6).toFixed(0);
  try {
    const id = await uploadWithProgress(`/api/upload?kind=${kind}&name=${encodeURIComponent(file.name)}`, file, (f) =>
      setStatus(`正在上传 ${Math.round(f * 100)}%（${mb} MB）`),
    );
    rememberJob(id);
    history.replaceState(null, "", `?job=${id}`);
    await followJob(id);
  } catch (err) {
    setStatus(`${err.message ?? err}`);
  }
}

async function followJob(id) {
  const started = performance.now();
  for (;;) {
    const res = await fetch(`/api/job/${id}`);
    const st = await res.json();
    if (!res.ok) return setStatus(st.error ?? "找不到这个任务");
    if (st.state === "done") {
      await refreshScenes();
      return loadScene(st.meta);
    }
    if (st.state === "error") return setStatus(`处理失败：${st.error}`);
    const t = Math.round((performance.now() - started) / 1000);
    const clock = `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
    if (st.state === "queued") {
      const wait = st.ahead ? `前面还有 ${st.ahead} 个任务` : "即将开始";
      const offline = st.workerOnline ? "" : "，处理端暂时离线，上线后自动处理";
      setStatus(`已上传，排队中（${wait}${offline}）· 可收藏本页链接稍后再看`);
    } else {
      const pct = st.stage === "training" ? ` ${Math.round(st.progress * 100)}%` : "";
      setStatus(`处理中 · ${STAGE_LABELS[st.stage] ?? st.message}${pct} · ${clock}`);
    }
    await sleep(3000);
  }
}

async function handleVideo(file) {
  preview.removeAttribute("src");
  setStatus(`正在上传视频（${(file.size / 1e6).toFixed(0)} MB）…`);
  try {
    const res = await fetch(`/api/capture?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
    const { job, error } = await res.json();
    if (!res.ok) throw new Error(error ?? res.statusText);
    for (;;) {
      await sleep(1500);
      const st = await (await fetch(`/api/jobs/${job}`)).json();
      if (st.state === "error") throw new Error(st.error);
      if (st.state === "done") {
        await refreshScenes();
        return loadScene(st.meta);
      }
      const pct = st.stage === "training" ? ` ${Math.round(st.progress * 100)}%` : "";
      const t = Math.round(st.elapsed);
      setStatus(`环绕重建 · ${STAGE_LABELS[st.stage] ?? st.message}${pct} · ${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`);
    }
  } catch (err) {
    setStatus(`重建失败：${String(err.message ?? err).split("\n")[0]}`);
  }
}

async function handleFile(file) {
  if (!file) return;
  const isVideo = file.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.name);
  if (S.hub) {
    const kind = isVideo ? "video" : "photo";
    if (!S.hubConfig.kinds?.includes(kind)) return setStatus("公网版只支持上传环绕视频");
    if (!isVideo && !file.type.startsWith("image/") && !/\.(heic|heif)$/i.test(file.name)) {
      return setStatus("请上传照片或视频");
    }
    return hubUpload(file, kind);
  }
  if (isVideo) return handleVideo(file);
  if (file.name.toLowerCase().endsWith(".ply")) {
    preview.removeAttribute("src");
    return loadScene(genericPlyMeta(file.name), new Uint8Array(await file.arrayBuffer()));
  }
  const url = URL.createObjectURL(file);
  preview.onload = () => {
    S.photoAspect = preview.naturalWidth / preview.naturalHeight;
    layout();
  };
  showPreview(url);
  setStatus("SHARP 正在从照片推理 3D 空间…（首次需加载模型）");
  try {
    const res = await fetch(`/api/convert?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
    const meta = await res.json();
    if (!res.ok) throw new Error(meta.error ?? res.statusText);
    await refreshScenes();
    await loadScene(meta);
  } catch (err) {
    setStatus(`生成失败：${err.message ?? err}`);
  } finally {
    preview.onload = null;
  }
}

// ---------------------------------------------------------------- input

window.addEventListener("resize", layout);

window.addEventListener("pointermove", (e) => {
  if (S.drag && e.pointerId === S.drag.id) {
    const dx = e.clientX - S.drag.x;
    const dy = e.clientY - S.drag.y;
    S.drag.x = e.clientX;
    S.drag.y = e.clientY;
    S.yawT = clamp(S.yawT + dx * 0.0015, -S.maxYaw, S.maxYaw);
    S.pitchT = clamp(S.pitchT + dy * 0.0015, -S.maxPitch, S.maxPitch);
    markInput();
    return;
  }
  if (S.orbit || S.source !== "mouse" || e.pointerType !== "mouse") return;
  const nx = (e.clientX / window.innerWidth) * 2 - 1;
  const ny = (e.clientY / window.innerHeight) * 2 - 1;
  S.headInput.set(nx * S.range.x, -ny * S.range.y, 0);
  markInput();
});

document.addEventListener("mouseleave", () => {
  if (S.source === "mouse") S.headInput.set(0, 0, 0);
});

stage.addEventListener("pointerdown", (e) => {
  dismissOnboardTip();
  if (S.orbit) return markInput();
  S.drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
  stage.setPointerCapture(e.pointerId);
  stage.classList.add("dragging");
  markInput();
});
const endDrag = (e) => {
  if (S.drag?.id !== e.pointerId) return;
  S.drag = null;
  stage.classList.remove("dragging");
};
stage.addEventListener("pointerup", endDrag);
stage.addEventListener("pointercancel", endDrag);
stage.addEventListener("dblclick", resetView);

stage.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    dismissOnboardTip();
    if (S.orbit) {
      markInput();
      requestAnimationFrame(() => {
        if (S.orbit) S.orbitDesiredDist = S.orbit.getDistance();
      });
      return;
    }
    const step = new THREE.Vector3(0, 0, e.deltaY * 0.0015 * S.walkSpeed).applyAxisAngle(Y_AXIS, S.yaw);
    S.walkT.add(step);
    clampWalk(S.walkT);
    markInput();
  },
  { passive: false },
);

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (e.code === "KeyR") resetView();
  else if (e.code === "KeyF") toggleFrame();
  else if (!S.orbit) S.keys.add(e.code);
  if (e.code.startsWith("Arrow")) e.preventDefault();
});
window.addEventListener("keyup", (e) => S.keys.delete(e.code));
window.addEventListener("blur", () => S.keys.clear());

// drag & drop (disabled on static share sites)
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  if (S.static) return;
  e.preventDefault();
  dragDepth++;
  $("#dropOverlay").classList.remove("hidden");
});
window.addEventListener("dragover", (e) => {
  if (!S.static) e.preventDefault();
});
window.addEventListener("dragleave", () => {
  if (S.static) return;
  if (--dragDepth <= 0) $("#dropOverlay").classList.add("hidden");
});
window.addEventListener("drop", (e) => {
  if (S.static) return;
  e.preventDefault();
  dragDepth = 0;
  $("#dropOverlay").classList.add("hidden");
  handleFile(e.dataTransfer.files[0]);
});
$("#fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
$("#videoInput").addEventListener("change", (e) => handleFile(e.target.files[0]));

// ---------------------------------------------------------------- toolbar

function toggleFrame() {
  S.immersive = !S.immersive;
  document.body.classList.toggle("immersive", S.immersive);
  $("#btnFrame").textContent = S.immersive ? "沉浸" : "窗口";
  layout();
}
$("#btnFrame").addEventListener("click", toggleFrame);

function currentShareUrl() {
  const url = new URL(location.href);
  url.search = "";
  if (S.hub && S.meta?.job && !S.meta.job.startsWith("demo-")) url.searchParams.set("job", S.meta.job);
  else if (S.meta?.name) url.searchParams.set("scene", S.meta.name);
  url.searchParams.set("share", "1");
  return url.toString();
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;opacity:0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}

let lastPosterUrl = "";
const shareModal = $("#shareModal");
const closeShare = () => shareModal.classList.add("hidden");
$("#btnShareClose").addEventListener("click", closeShare);
shareModal.addEventListener("click", (e) => {
  if (e.target === shareModal) closeShare();
});

$("#btnShare").addEventListener("click", async () => {
  if (!S.meta) return;
  const shareUrl = currentShareUrl();
  const title = S.meta.title || S.meta.name;
  const subtitle =
    S.meta.kind === "orbit"
      ? `${S.orbitArc ? `可环绕 ${S.meta.orbit.arcDegrees ?? "部分"}°` : "360° 环绕"} · 手机直接拖动体验`
      : "单图 3D 空间 · 手机晃动即可体验立体感";
  shareModal.classList.remove("hidden");
  $("#posterImg").removeAttribute("src");
  try {
    lastPosterUrl = await buildSharePoster({
      url: shareUrl,
      title,
      subtitle,
      previewSrc: S.meta.preview,
    });
    $("#posterImg").src = lastPosterUrl;
  } catch (err) {
    closeShare();
    const ok = await copyText(shareUrl);
    setStatus(ok ? "分享链接已复制" : `海报生成失败：${err.message ?? err}`);
    setTimeout(() => setStatus(null), 2500);
  }
});

$("#btnCopyLink").addEventListener("click", async () => {
  const url = currentShareUrl();
  const ok = await copyText(url);
  setStatus(ok ? "分享链接已复制，可直接粘贴到微信" : `请手动复制：${url}`);
  setTimeout(() => setStatus(null), 2500);
});

$("#btnSavePoster").addEventListener("click", async () => {
  if (!lastPosterUrl) return;
  const filename = `${S.meta?.name || "spatial-scene"}-poster.png`;
  // On iOS Safari, <a download> saves to the hidden Files app instead of Photos;
  // use the native Share Sheet with a PNG File so "存储图像" saves directly to Photos.
  if (IS_MOBILE) {
    try {
      const blob = await (await fetch(lastPosterUrl)).blob();
      const file = new File([blob], filename, { type: "image/png" });
      if (navigator.canShare?.({ files: [file] })) {
        await navigator.share({ files: [file], title: S.meta?.title || "3D 空间海报" });
        return;
      }
    } catch (err) {
      if (err?.name === "AbortError") return;
    }
    const tip = document.querySelector(".poster-tip");
    if (tip) {
      tip.textContent = "请直接长按上方海报图片 → 选择「保存到相册」或「转发」";
      tip.style.color = "#fff";
    }
    return;
  }
  const a = document.createElement("a");
  a.href = lastPosterUrl;
  a.download = filename;
  a.click();
});

function updateHint(orbitMode = Boolean(S.orbit)) {
  if (S.stereo) $("#hint").textContent = S.stereoMode === "cross" ? HINT_STEREO_CROSS : HINT_STEREO_PARALLEL;
  else $("#hint").textContent = orbitMode ? HINT_ORBIT : HINT_PHOTO;
}

function readFlag(key) {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}
function writeFlag(key) {
  try {
    localStorage.setItem(key, "1");
  } catch {}
}

let tipTimer = null;
const gestureGuide = $("#gestureGuide");

function dismissOnboardTip() {
  if (gestureGuide.classList.contains("hidden") || gestureGuide.classList.contains("fade-out")) return;
  clearTimeout(tipTimer);
  tipTimer = null;
  writeFlag("spatial.seenGesture2");
  gestureGuide.classList.add("fade-out");
  setTimeout(() => {
    gestureGuide.classList.add("hidden");
    gestureGuide.classList.remove("fade-out");
  }, 420);
}

function showFirstVisitTip() {
  if (readFlag("spatial.seenGesture2") || S.stereo) return;
  writeFlag("spatial.seenGesture2");
  $("#gLabelDrag").textContent = IS_MOBILE ? "拖动旋转" : "拖拽旋转";
  $("#gLabelZoom").textContent = IS_MOBILE ? "双指缩放" : "滚轮缩放";
  $("#gLabelPan").textContent = IS_MOBILE ? "双指平移" : "右键平移";
  gestureGuide.classList.remove("hidden", "fade-out");
  clearTimeout(tipTimer);
  tipTimer = setTimeout(dismissOnboardTip, 6500);
}

const helpModal = $("#helpModal");
const closeHelp = () => helpModal.classList.add("hidden");
$("#btnHelp").addEventListener("click", () => {
  dismissOnboardTip();
  if (!IS_MOBILE) {
    $("#helpTouchLabel").textContent = "鼠标互动";
    $("#helpTouchDesc").textContent = "左键拖拽旋转 · 滚轮缩放 · 右键拖拽平移 · 双击复位";
  }
  helpModal.classList.remove("hidden");
});
$("#btnHelpClose").addEventListener("click", closeHelp);
$("#btnHelpOk").addEventListener("click", closeHelp);
helpModal.addEventListener("click", (e) => {
  if (e.target === helpModal) closeHelp();
});

$("#btnStereo").addEventListener("click", (e) => {
  dismissOnboardTip();
  S.stereo = !S.stereo;
  document.body.classList.toggle("stereo", S.stereo);
  e.currentTarget.classList.toggle("active", S.stereo);
  updateHint();
  layout();
  if (S.stereo && !readFlag("spatial.seenStereo")) {
    writeFlag("spatial.seenStereo");
    setStatus("放松双眼像看远处，让上方两白点合二为一即现 3D");
    setTimeout(() => setStatus(null), 3500);
  }
});
$("#btnReset").addEventListener("click", resetView);
$("#btnExpand").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  const scene = S.meta?.name;
  if (!scene || S.meta.core) return;
  btn.disabled = true;
  const t0 = performance.now();
  const tick = () => {
    const s = Math.round((performance.now() - t0) / 1000);
    setStatus(`SDXL 正在本地扩展画面四周，然后 SHARP 重建… ${s}s（首次需加载模型）`);
  };
  tick();
  const timer = setInterval(tick, 500);
  try {
    const res = await fetch(`/api/expand?scene=${encodeURIComponent(scene)}`, { method: "POST" });
    const meta = await res.json();
    if (!res.ok) throw new Error(meta.error ?? res.statusText);
    clearInterval(timer);
    await refreshScenes();
    await loadScene(meta);
  } catch (err) {
    clearInterval(timer);
    setStatus(`扩图失败：${err.message ?? err}`);
    btn.disabled = false;
  }
});
$("#btnRange").addEventListener("click", () => {
  S.rangeIndex = (S.rangeIndex + 1) % RANGE_STEPS.length;
  applyRange();
});
$("#btnSway").addEventListener("click", (e) => {
  S.sway = !S.sway;
  e.currentTarget.classList.toggle("active", S.sway);
});

function useSource(src) {
  if (S.source === "webcam" && src !== "webcam") {
    S.tracker?.stop();
    S.tracker = null;
    headDot.classList.add("hidden");
    $("#btnHead").classList.remove("active");
  }
  if (S.source === "gyro" && src !== "gyro") {
    window.removeEventListener("deviceorientation", onOrientation);
    $("#btnGyro").classList.remove("active");
  }
  S.source = src;
  S.headInput.set(0, 0, 0);
  S.headPoseT.set(0, 0, 0);
}

$("#btnHead").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  if (S.source === "webcam") return useSource("mouse");
  useSource("webcam");
  btn.disabled = true;
  setStatus("正在请求前置摄像头…");
  let tracker = null;
  try {
    const { HeadTracker } = await import("./headtrack.js");
    tracker = new HeadTracker((pose) => {
      headDot.classList.toggle("ok", pose.found);
      if (!pose.found || S.source !== "webcam") return;
      const nx = clamp(pose.x * 1.4, -1, 1);
      const ny = clamp(pose.y * 1.4, -1, 1);
      const nz = clamp(pose.z * 1.3, -0.6, 0.8);
      if (S.orbit) {
        S.headPoseT.set(nx, ny, nz);
      } else {
        const r = S.range;
        S.headInput.set(nx * r.x, ny * r.y, nz * r.z);
      }
    });
    await tracker.start((msg) => setStatus(msg));
    S.tracker = tracker;
    btn.classList.add("active");
    headDot.classList.remove("hidden");
    setStatus("头部追踪已开启 · 上下左右偏头或凑近屏幕体验全息窗");
    setTimeout(() => setStatus(null), 2600);
  } catch (err) {
    tracker?.stop();
    useSource("mouse");
    setStatus(`摄像头不可用：${err.message ?? err}`);
    setTimeout(() => setStatus(null), 3500);
  } finally {
    btn.disabled = false;
  }
});

function onOrientation(e) {
  if (e.beta == null || e.gamma == null) return;
  const angle = screen.orientation?.angle ?? window.orientation ?? 0;
  // Map tilt to screen-relative horizontal (gx) and vertical (gy) axes in portrait & landscape.
  let gx = e.gamma;
  let gy = e.beta;
  if (angle === 90) {
    gx = e.beta;
    gy = -e.gamma;
  } else if (angle === -90 || angle === 270) {
    gx = -e.beta;
    gy = e.gamma;
  } else if (angle === 180) {
    gx = -e.gamma;
    gy = -e.beta;
  }
  if (!S.gyroBase) S.gyroBase = { x: gx, y: gy };
  const dx = clamp((gx - S.gyroBase.x) / 18, -1, 1);
  const dy = clamp((gy - S.gyroBase.y) / 18, -1, 1);
  S.gyro.tx = dx;
  S.gyro.ty = dy;
  if (!S.orbit) {
    // Tilting the phone is like moving your eye the opposite way around a window.
    S.headInput.set(-dx * S.range.x, dy * S.range.y, 0);
  }
}

window.addEventListener("orientationchange", () => {
  S.gyroBase = null;
  setTimeout(layout, 120);
});

if ("DeviceOrientationEvent" in window && IS_MOBILE) {
  $("#btnGyro").classList.remove("hidden");
}
let gyroHintTimer = null;
function showGyroHint() {
  clearTimeout(tipTimer);
  gestureGuide.classList.add("hidden");
  gestureGuide.classList.remove("fade-out");
  const el = $("#gyroHint");
  el.classList.remove("hidden");
  clearTimeout(gyroHintTimer);
  gyroHintTimer = setTimeout(() => el.classList.add("hidden"), 2800);
}

$("#btnGyro").addEventListener("click", async (e) => {
  dismissOnboardTip();
  const btn = e.currentTarget;
  if (S.source === "gyro") {
    $("#gyroHint").classList.add("hidden");
    return useSource("mouse");
  }
  try {
    if (typeof DeviceOrientationEvent.requestPermission === "function") {
      const res = await DeviceOrientationEvent.requestPermission();
      if (res !== "granted") {
        setStatus("未授予陀螺仪权限");
        setTimeout(() => setStatus(null), 2500);
        return;
      }
    }
  } catch {
    setStatus("陀螺仪需要通过 HTTPS 网页访问才能启用");
    setTimeout(() => setStatus(null), 3000);
    return;
  }
  useSource("gyro");
  S.gyroBase = null;
  window.addEventListener("deviceorientation", onOrientation);
  btn.classList.add("active");
  showGyroHint();
});

// WebXR AR (Android Chrome ARCore 6DoF walk-around) + VR (Vision Pro / Quest).
const AR_ANCHOR = new THREE.Vector3(0, -0.15, -1.2);
const arQUp = new THREE.Quaternion();
const arQYaw = new THREE.Quaternion();
const arQAlign = new THREE.Quaternion();
const arVec = new THREE.Vector3();

function applyArWorldTransform() {
  if (S.orbit && S.meta?.orbit) {
    const o = S.meta.orbit;
    const up = arVec.fromArray(o.up).normalize();
    arQUp.setFromUnitVectors(up, Y_AXIS);
    const dirToCam = S.orbitStart.clone().sub(S.orbitPivot).applyQuaternion(arQUp);
    dirToCam.y = 0;
    const yaw = dirToCam.lengthSq() > 1e-6 ? Math.atan2(dirToCam.x, dirToCam.z) : 0;
    arQYaw.setFromAxisAngle(Y_AXIS, -yaw);
    arQAlign.copy(arQYaw).multiply(arQUp);
    const scale = (1.2 / Math.max(o.radius, 0.2)) * S.arScaleMult;
    world.quaternion.copy(arQAlign);
    world.scale.setScalar(scale);
    const pivotAr = S.orbitPivot.clone().applyQuaternion(arQAlign).multiplyScalar(scale);
    world.position.copy(AR_ANCHOR).sub(pivotAr);
  } else {
    world.quaternion.identity();
    world.scale.setScalar(S.arScaleMult);
    world.position.set(0, 0, 0);
  }
}

let sparkXr = null;
if (renderer) {
  sparkXr = new SparkXr({
    renderer,
    element: $("#btnXr"),
    mode: "arvr",
    referenceSpaceType: "local",
    button: {
      enterArText: "进入 AR",
      exitArText: "退出 AR",
      enterVrText: "进入 VR",
      exitVrText: "退出 VR",
    },
    sessionInit: {
      optionalFeatures: ["dom-overlay"],
      domOverlay: { root: document.body },
    },
    onEnterXr: () => {
      if (S.stereo) $("#btnStereo").click();
      if (S.source === "gyro") useSource("mouse");
      S.arScaleMult = 1;
      document.body.classList.add("xr-active");
      rig.position.set(0, 0, 0);
      rig.rotation.set(0, 0, 0);
      camera.up.copy(Y_AXIS);
      camera.position.set(0, 0, 0);
      camera.quaternion.identity();
      applyArWorldTransform();
    },
    onExitXr: () => {
      document.body.classList.remove("xr-active");
      world.position.set(0, 0, 0);
      world.quaternion.identity();
      world.scale.setScalar(1);
      if (S.orbit && S.meta?.orbit) {
        camera.up.fromArray(S.meta.orbit.up);
        aimAtFirstFrame();
      }
      layout();
    },
  });
}

$("#btnArSmaller").addEventListener("click", () => {
  S.arScaleMult = clamp(S.arScaleMult * 0.78, 0.25, 3.5);
  applyArWorldTransform();
});
$("#btnArLarger").addEventListener("click", () => {
  S.arScaleMult = clamp(S.arScaleMult * 1.28, 0.25, 3.5);
  applyArWorldTransform();
});
$("#btnArExit").addEventListener("click", () => sparkXr?.toggleXr());

// ---------------------------------------------------------------- boot

// ?scene=<name>&share=1&stereo=cross|parallel&depth=<step index>&sway=0 open a specific view.
const params = new URLSearchParams(location.search);
if (params.get("share") === "1" || params.get("view") === "share") {
  S.shareView = true;
  document.body.classList.add("share-view");
}
if (params.get("sway") === "0") $("#btnSway").click();
if (params.has("depth")) {
  S.stereoIndex = clamp(Number(params.get("depth")) || 0, 0, STEREO_STEPS.length - 1);
}
if (params.get("stereo") === "cross") S.stereoMode = "cross";
else if (params.get("stereo") === "parallel") S.stereoMode = "parallel";
if (params.has("stereo")) $("#btnStereo").click();

async function boot() {
  layout();
  // Detect static export (./scenes.json) or public hub (/api/config) in parallel.
  const [staticRes, configRes] = await Promise.all([
    fetch("./scenes.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch("/api/config").then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  if (staticRes && Array.isArray(staticRes.scenes)) {
    S.static = true;
    S.staticScenes = staticRes.scenes;
    document.body.classList.add("static");
  } else {
    const config = configRes ?? {};
    S.hub = config.mode === "hub";
    S.hubConfig = config;
    document.body.classList.toggle("hub", S.hub);
    if (S.hub && !config.kinds?.includes("photo")) $("#fileInput").closest("label").classList.add("hidden");
  }
  layout();
  try {
    const scenes = await refreshScenes();
    const job = params.get("job");
    if (S.hub && job) {
      rememberJob(job);
      document.body.classList.add("ready");
      return followJob(job);
    }
    const wanted = scenes.find((m) => m.name === params.get("scene")) ?? scenes[0];
    if (wanted) {
      loadScene(wanted);
      // configure(wanted) runs synchronously before the first await, so orbit-mode is set now.
      document.body.classList.add("ready");
    } else {
      document.body.classList.add("ready");
      setStatus(S.static ? "暂无可展示的 3D 场景" : S.hub ? "上传一段绕物体一圈拍摄的视频开始" : "拖入一张照片开始");
    }
  } catch {
    document.body.classList.add("ready");
    setStatus(S.hub || S.static ? "场景加载失败，请稍后刷新" : "无法连接本地服务，请运行 server.py");
  }
}
boot();
