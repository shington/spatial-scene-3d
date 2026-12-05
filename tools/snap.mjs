// Headless screenshot of the viewer:
//   node --experimental-websocket tools/snap.mjs <url> <out.png> [width height waitMs] [js-before-shot]
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const [url, out, width = "1400", height = "820", waitMs = "2500", beforeShot = ""] = process.argv.slice(2);
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=/tmp/spatial-snap-${port}`,
  `--window-size=${width},${height}`, "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist",
  "--no-first-run", "--no-default-browser-check", "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try {
    target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page");
  } catch {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
const problems = [];
ws.addEventListener("message", (e) => {
  const msg = JSON.parse(e.data);
  if (msg.method === "Runtime.exceptionThrown") problems.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text);
  if (msg.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(msg.params.type)) {
    problems.push(msg.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 400));
  }
  if (pending.has(msg.id)) pending.get(msg.id)(msg.result ?? msg);
  pending.delete(msg.id);
});
const send = (method, params = {}) =>
  new Promise((r) => {
    pending.set(++id, r);
    ws.send(JSON.stringify({ id, method, params }));
  });
const evaluate = async (expr) =>
  (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.value;

await send("Runtime.enable");
await send("Page.navigate", { url });
let ready = false;
for (let i = 0; i < 300 && !ready; i++) {
  await sleep(200);
  ready = await evaluate(
    "document.readyState === 'complete' && document.querySelector('#status')?.classList.contains('hidden') && !document.querySelector('#preview').classList.contains('show')",
  );
}
await sleep(Number(waitMs));
if (beforeShot) console.log("js:", await evaluate(beforeShot));
const info = await evaluate("document.querySelector('#sceneInfo').textContent");
// SNAP_FRAMES=N SNAP_INTERVAL=ms: a burst named out_00.png, out_01.png, ... (for GIFs).
const frames = Number(process.env.SNAP_FRAMES ?? 1);
for (let i = 0; i < frames; i++) {
  const shot = await send("Page.captureScreenshot", { format: "png" });
  const name = frames > 1 ? out.replace(/\.png$/, `_${String(i).padStart(2, "0")}.png`) : out;
  writeFileSync(name, Buffer.from(shot.data, "base64"));
  if (i < frames - 1) await sleep(Number(process.env.SNAP_INTERVAL ?? 100));
}
console.log(ready ? "ready" : "timeout", "|", info, "->", out);
for (const p of problems) console.log("console:", p);
ws.close();
chrome.kill();
process.exit(0);
