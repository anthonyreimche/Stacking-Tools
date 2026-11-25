// Visual repro harness (dev tool, not shipped): run with
//   node --experimental-strip-types scripts/repro-visual.ts
// then scripts/bin2png.ps1 to view. Synthesizes a realistic sweep: synthesizes a
// realistic panorama sweep — gradient sky + clouds + dark textured ground,
// auto-exposure sweep, per-frame tone curves, vignette, polarization-style
// horizontal gradients, camera roll and barrel distortion — runs the REAL
// stitcher both ways, and writes raw RGB dumps for visual inspection.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import { stitchCylindrical, type CylFrameSource } from "../src/pano-cyl.ts";
import { stitchPanorama } from "../src/pano.ts";
import { undistortNorm } from "../src/pano-rot.ts";
import type { CV, Mat } from "../src/cv.ts";

const require = createRequire(import.meta.url);
let mod: any = require("@techstark/opencv-js");
if (typeof mod === "function") mod = mod({});
const cv: CV = await new Promise((resolve) => {
  if (mod && typeof mod.Mat === "function") return resolve(mod);
  if (typeof mod.then === "function") return void mod.then(resolve);
  mod.onRuntimeInitialized = () => resolve(mod);
});

// ── Scene ────────────────────────────────────────────────────────────────────
const TW = 2200;
const TH = 520;
const HORIZON = 300;
let seed = 987123;
const rnd = () => {
  seed = (seed * 1103515245 + 12345) & 0x7fffffff;
  return seed / 0x7fffffff;
};

const scene = new cv.Mat(TH, TW, cv.CV_8UC3);
{
  const d = scene.data;
  // Sky: vertical gradient, deep blue up top → pale at the horizon.
  for (let y = 0; y < HORIZON; y++) {
    const t = y / HORIZON;
    for (let x = 0; x < TW; x++) {
      const i = (y * TW + x) * 3;
      d[i] = Math.round(52 + 130 * t);
      d[i + 1] = Math.round(105 + 100 * t);
      d[i + 2] = Math.round(190 + 30 * t);
    }
  }
  // Ground: dark green random 4px blocks — hard corners with distinctive
  // neighbourhoods, the texture ORB matches reliably (like the e2e's richBase).
  {
    const gh = TH - HORIZON;
    const low = new cv.Mat(gh >> 2, TW >> 2, cv.CV_8UC3);
    const ld = low.data;
    for (let i = 0; i < ld.length; i += 3) {
      const n = rnd();
      ld[i] = Math.round(22 + 60 * n);
      ld[i + 1] = Math.round(46 + 95 * n);
      ld[i + 2] = Math.round(22 + 50 * n);
    }
    const up = new cv.Mat();
    cv.resize(low, up, new cv.Size(TW, gh), 0, 0, cv.INTER_NEAREST);
    low.delete();
    const groundRoi = scene.roi(new cv.Rect(0, HORIZON, TW, gh));
    up.copyTo(groundRoi);
    groundRoi.delete();
    up.delete();
  }
  // Clouds: soft white blobs in the sky.
  for (let k = 0; k < 26; k++) {
    const cx = rnd() * TW;
    const cyy = rnd() * HORIZON * 0.85;
    const rx = 40 + rnd() * 110;
    const ry = 14 + rnd() * 34;
    const amp = 0.5 + rnd() * 0.5;
    const x0 = Math.max(0, Math.floor(cx - 3 * rx));
    const x1 = Math.min(TW, Math.ceil(cx + 3 * rx));
    const y0 = Math.max(0, Math.floor(cyy - 3 * ry));
    const y1 = Math.min(HORIZON, Math.ceil(cyy + 3 * ry));
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        const g = Math.exp(-(((x - cx) / rx) ** 2 + ((y - cyy) / ry) ** 2));
        if (g < 0.03) continue;
        const i = (y * TW + x) * 3;
        const w = amp * g;
        d[i] = Math.round(d[i] * (1 - w) + 242 * w);
        d[i + 1] = Math.round(d[i + 1] * (1 - w) + 244 * w);
        d[i + 2] = Math.round(d[i + 2] * (1 - w) + 246 * w);
      }
  }
}

dump("scene", TW, TH, new Uint8Array(scene.data));

// ── Frames: view the cylinder through a flawed camera + flawed photometry ────
const FW = 480;
const FH = 340;
const f = 430;
const K1 = -0.08;
interface Shot {
  du: number;
  roll: number;
  exposure: number;
  gamma: number;
  polar: number;
}
const shots: Shot[] = [
  { du: -750, roll: 0.5, exposure: 1.0, gamma: 1.0, polar: 0.08 },
  { du: -450, roll: -0.6, exposure: 0.86, gamma: 1.07, polar: -0.07 },
  { du: -150, roll: 0.4, exposure: 0.74, gamma: 1.13, polar: 0.07 },
  { du: 150, roll: -0.5, exposure: 0.7, gamma: 1.15, polar: -0.08 },
  { du: 450, roll: 0.6, exposure: 0.66, gamma: 1.18, polar: 0.08 },
  { du: 750, roll: -0.4, exposure: 0.6, gamma: 1.22, polar: -0.06 },
];
const CLEAN = process.env.CLEAN === "1"; // disable photometric defects
const frames: Mat[] = shots.map(({ du, roll, exposure, gamma, polar }) => {
  if (CLEAN) {
    exposure = 1;
    gamma = 1;
    polar = 0;
  }
  const th = (roll * Math.PI) / 180;
  const cr = Math.cos(th);
  const sr = Math.sin(th);
  const mapX = new cv.Mat(FH, FW, cv.CV_32FC1);
  const mapY = new cv.Mat(FH, FW, cv.CV_32FC1);
  for (let r = 0; r < FH; r++) {
    const yd = r - FH / 2;
    for (let c = 0; c < FW; c++) {
      const xd = c - FW / 2;
      const u = undistortNorm(xd / f, yd / f, K1, 0);
      const x0 = u.x * f;
      const y0 = u.y * f;
      const x = cr * x0 - sr * y0;
      const y = sr * x0 + cr * y0;
      const dd = Math.sqrt(x * x + f * f);
      const idx = r * FW + c;
      mapX.data32F[idx] = f * Math.atan(x / f) + du + TW / 2;
      mapY.data32F[idx] = (f * y) / dd + TH / 2;
    }
  }
  const frame = new cv.Mat();
  cv.remap(scene, frame, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
  mapX.delete();
  mapY.delete();
  const d = frame.data;
  const rMax = Math.hypot(FW / 2, FH / 2);
  for (let r = 0; r < FH; r++)
    for (let c = 0; c < FW; c++) {
      const vig = CLEAN ? 1 : 1 - 0.28 * (Math.hypot(c - FW / 2, r - FH / 2) / rMax) ** 2;
      const pol = 1 + polar * (c / FW - 0.5);
      const i3 = (r * FW + c) * 3;
      for (let ch = 0; ch < 3; ch++)
        d[i3 + ch] = Math.round(
          255 * Math.pow((d[i3 + ch] * vig * pol * exposure) / 255, gamma),
        );
    }
  return frame;
});

// A cloud that MOVED between shots: painted into frames 2 and 3 at different
// scene positions — the deghost must show it once, never doubled.
function paintBlob(frame: Mat, cx: number, cy: number, r: number): void {
  const d = frame.data;
  for (let y = Math.max(0, cy - 2 * r); y < Math.min(FH, cy + 2 * r); y++)
    for (let x = Math.max(0, cx - 2 * r); x < Math.min(FW, cx + 2 * r); x++) {
      const g = Math.exp(-(((x - cx) / r) ** 2 + ((y - cy) / r) ** 2));
      if (g < 0.05) continue;
      const i3 = (y * FW + x) * 3;
      for (let ch = 0; ch < 3; ch++)
        d[i3 + ch] = Math.round(d[i3 + ch] * (1 - g) + 235 * g);
    }
}
paintBlob(frames[2], 388, 92, 15);
paintBlob(frames[3], 118, 96, 15); // ~26 px of scene motion

// ── Runs ─────────────────────────────────────────────────────────────────────
function dump(name: string, w: number, h: number, rgb: Uint8Array): void {
  const head = Buffer.alloc(8);
  head.writeInt32LE(w, 0);
  head.writeInt32LE(h, 4);
  writeFileSync(`__repro_${name}.bin`, Buffer.concat([head, Buffer.from(rgb)]));
  console.log(`wrote __repro_${name}.bin ${w}x${h}`);
}

async function runCyl(name: string, seams: boolean): Promise<void> {
  const sources: CylFrameSource[] = frames.map((frame) => ({
    width: FW,
    height: FH,
    focal35: (f / FW) * 36,
    decodeRows: (sy: number, sh: number) => {
      const roi = frame.roi(new cv.Rect(0, sy, FW, sh));
      const out = new cv.Mat();
      roi.copyTo(out);
      roi.delete();
      return Promise.resolve(out);
    },
    decodeSmall: () => {
      const out = new cv.Mat();
      frame.copyTo(out);
      return Promise.resolve(out);
    },
  }));
  const strips: { y: number; data: Uint16Array }[] = [];
  let W = 0;
  let H = 0;
  const res = await stitchCylindrical(cv, sources, {
    nfeatures: 6000,
    straighten: true,
    seams,
    memoryBudget: 80e6,
    emitStrip: (y, h, w, data) => {
      strips.push({ y, data });
      W = w;
    },
  });
  W = res.canvasW;
  H = res.canvasH;
  const rgb = new Uint8Array(W * H * 3);
  for (const s of strips) {
    const off = s.y * W * 3;
    for (let i = 0; i < s.data.length; i++) rgb[off + i] = s.data[i] >> 8;
  }
  dump(name, W, H, rgb);
}

async function runPlanar(name: string, seams: boolean): Promise<void> {
  const use = frames.slice(1, 4).map((m) => {
    const out = new cv.Mat();
    m.copyTo(out);
    return out;
  });
  const hero = await stitchPanorama(cv, use, {
    blend: "multiband",
    seams,
    maxCanvasMP: 100,
  });
  const h8 = new cv.Mat();
  hero.convertTo(h8, cv.CV_8UC3);
  dump(name, h8.cols, h8.rows, new Uint8Array(h8.data));
  h8.delete();
  hero.delete();
  use.forEach((m) => m.delete());
}

await runCyl("cyl_seams", true);
await runCyl("cyl_smooth", false);
await runPlanar("planar_seams", true);
await runPlanar("planar_smooth", false);
console.log("done");
