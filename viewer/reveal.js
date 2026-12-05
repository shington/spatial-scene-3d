import * as THREE from "three";
import { dyno } from "@sparkjsdev/spark";

// Scene-made loading animation: every splat first shrinks to a glowing dot that drifts
// in to its real position (the scene appears as a twinkling 3D point lattice), then a
// glowing wavefront sweeps out from the focus and grows each dot back into its splat.
// Runs as a Spark object-space modifier, so it uses the scene's own splats and keeps
// correct depth sorting; the modifier is removed when the sweep ends.

const DOT_COUNT = 35000;

const GLSL = dyno.unindent(`
  float revealHash(int i) {
    uint x = uint(i) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return float(x) / 4294967295.0;
  }
  vec3 revealDir(float a, float b) {
    float z = a * 2.0 - 1.0;
    float t = b * 6.2831853;
    float r = sqrt(max(0.0, 1.0 - z * z));
    return vec3(r * cos(t), r * sin(t), z);
  }
`);

/**
 * @param {import("@sparkjsdev/spark").SplatMesh} splat
 * @param {{origin: THREE.Vector3, eye: THREE.Vector3, radius: number, numSplats: number}} opts
 *   origin/eye are in the splat's object space: where the wave starts, and the viewpoint
 *   used to keep dots a constant on-screen size.
 */
export function attachReveal(splat, { origin, eye, radius, numSplats }) {
  const progress = dyno.dynoFloat(0);
  const time = dyno.dynoFloat(0);
  const uOrigin = dyno.dynoVec3(origin.clone());
  const uEye = dyno.dynoVec3(eye.clone());
  const uRadius = dyno.dynoFloat(radius);
  // Dots only read as a lattice while sparse: past ~40k on screen they merge into a
  // white haze, so million-splat photo scenes show a random subset.
  const uDensity = dyno.dynoFloat(THREE.MathUtils.clamp(DOT_COUNT / Math.max(numSplats, 1), 0.01, 1));
  const uDot = dyno.dynoFloat(0.0009);

  const effect = dyno.dyno({
    inTypes: { gsplat: dyno.Gsplat, p: "float", time: "float", origin: "vec3", eye: "vec3", radius: "float", density: "float", dotSize: "float" },
    outTypes: { gsplat: dyno.Gsplat },
    globals: () => [GLSL],
    statements: ({ inputs, outputs }) => {
      const { gsplat, p, time: t, origin: o, eye: e, radius: R, density, dotSize } = inputs;
      const out = outputs.gsplat;
      return dyno.unindentLines(`
        ${out} = ${gsplat};
        float h1 = revealHash(${gsplat}.index);
        float h2 = revealHash(${gsplat}.index + 7919);
        vec3 c = ${gsplat}.center;
        float d = length(c - ${o});
        float band = 0.14 * ${R};
        // The front starts behind the origin so the assembled lattice holds for a beat.
        float front = (${p} * 1.4 - 0.2) * ${R} - h1 * 0.1 * ${R};
        float shown = 1.0 - smoothstep(front - band, front, d);
        float gather = smoothstep(0.0, 0.22, ${p});
        vec3 pos = c + revealDir(h1, h2) * ${R} * 0.12 * (0.35 + h2) * (1.0 - gather);
        float rim = exp(-pow((d - front) / band, 2.0)) * (1.0 - shown);
        // Sized from where the dot is drawn, so scattered dots keep a constant pixel size.
        float dotScale = ${dotSize} * length(pos - ${e}) * (1.0 + 1.8 * rim);
        float twinkle = 0.65 + 0.35 * sin(${t} * 5.0 + h1 * 60.0);
        float visible = step(h2, ${density}) * smoothstep(0.0, 0.12, ${p} + 0.04);
        vec3 glow = min(${gsplat}.rgba.rgb * 1.2 + 0.14 + rim * 0.5, vec3(1.0));
        float dotAlpha = 0.85 * twinkle * visible;
        ${out}.center = mix(pos, c, shown);
        ${out}.scales = mix(vec3(dotScale), ${gsplat}.scales, shown);
        ${out}.rgba = vec4(mix(glow, ${gsplat}.rgba.rgb, shown), mix(dotAlpha, ${gsplat}.rgba.a, shown));
      `);
    },
  });

  splat.objectModifier = dyno.dynoBlock({ gsplat: dyno.Gsplat }, { gsplat: dyno.Gsplat }, ({ gsplat }) => ({
    gsplat: effect.apply({
      gsplat, p: progress, time, origin: uOrigin, eye: uEye, radius: uRadius, density: uDensity, dotSize: uDot,
    }).gsplat,
  }));
  splat.updateGenerator();

  let start = -1;
  return {
    /** Advance; returns true once the sweep has finished and the modifier is removed. */
    step(now, duration, playing) {
      time.value = now;
      if (playing && start < 0) start = now;
      const t = start < 0 ? 0 : THREE.MathUtils.clamp((now - start) / duration, 0, 1);
      progress.value = t * t * (3 - 2 * t);
      if (t >= 1) {
        splat.objectModifier = undefined;
        splat.updateGenerator();
        return true;
      }
      splat.updateVersion();
      return false;
    },
  };
}
