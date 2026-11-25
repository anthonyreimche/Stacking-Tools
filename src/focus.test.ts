// Focus stacking against a synthetic stack with a KNOWN all-in-focus truth:
// a textured scene with a depth map, rendered as slices whose defocus grows
// with |depth − focus|, plus the real-world defects — focus breathing (scale),
// handheld drift, exposure drift — that the aligner and fuser must absorb.

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV, Mat } from "./cv.ts";
import { focusStack, type FocusMethod } from "./focus.ts";

const require = createRequire(import.meta.url);
let cv: CV;

test.before(async () => {
  let mod: any = require("@techstark/opencv-js");
  if (typeof mod === "function") mod = mod({});
  cv = await new Promise<CV>((resolve) => {
    if (mod && typeof mod.Mat === "function") return resolve(mod);
    if (typeof mod.then === "function") return void mod.then(resolve);
    mod.onRuntimeInitialized = () => resolve(mod);
  });
});

const W = 320;
const H = 220;
const N = 5;
const REF = N >> 1;

interface StackDefects {
  breathing: boolean;
  drift: boolean;
  exposure: boolean;
}

/** Sharp scene: coloured random blocks, thin dark grid lines, a raised disc. */
function makeSharp(): Mat {
  let seed = 31337;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new cv.Mat(H >> 2, W >> 2, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i += 3) {
    const n = rnd();
    low.data[i] = Math.round(60 + 120 * n);
    low.data[i + 1] = Math.round(70 + 100 * rnd());
    low.data[i + 2] = Math.round(40 + 90 * n);
  }
  const sharp = new cv.Mat();
  cv.resize(low, sharp, new cv.Size(W, H), 0, 0, cv.INTER_NEAREST);
  low.delete();
  const d = sharp.data;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 3;
      if (x % 40 === 0 || y % 40 === 0) { d[i] = 20; d[i + 1] = 20; d[i + 2] = 20; }
      const r = Math.hypot(x - 165, y - 110);
      if (r < 36) { const rim = r > 31; d[i] = rim ? 250 : 200; d[i + 1] = rim ? 240 : 70; d[i + 2] = rim ? 200 : 40; }
    }
  return sharp;
}

/** Slices focused from the near edge to the far edge of a tilted plane. */
function makeStack(sharp: Mat, defects: StackDefects): Mat[] {
  const depth = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      depth[y * W + x] = Math.hypot(x - 165, y - 110) < 36 ? 0.15 : x / W;
  const sigmas = [0, 1, 2, 3, 4.5, 6, 8];
  const blurred = sigmas.map((s) => {
    const m = new cv.Mat();
    if (s === 0) sharp.copyTo(m);
    else cv.GaussianBlur(sharp, m, new cv.Size(Math.ceil(s * 3) * 2 + 1, Math.ceil(s * 3) * 2 + 1), s);
    return m;
  });
  const frames: Mat[] = [];
  for (let k = 0; k < N; k++) {
    const focus = k / (N - 1);
    const slice = new cv.Mat(H, W, cv.CV_8UC3);
    const o = slice.data;
    for (let p = 0; p < W * H; p++) {
      const sig = 12 * Math.abs(depth[p] - focus);
      let j = 0;
      while (j + 1 < sigmas.length && sigmas[j + 1] <= sig) j++;
      const t = j + 1 < sigmas.length ? (sig - sigmas[j]) / (sigmas[j + 1] - sigmas[j]) : 0;
      const a = blurred[j].data;
      const b = blurred[Math.min(j + 1, sigmas.length - 1)].data;
      for (let ch = 0; ch < 3; ch++) o[p * 3 + ch] = Math.round(a[p * 3 + ch] * (1 - t) + b[p * 3 + ch] * t);
    }
    const s = defects.breathing ? 1 + 0.008 * (k - REF) : 1;
    const dx = defects.drift ? Math.round(3 * Math.sin(k * 1.7)) : 0;
    const dy = defects.drift ? Math.round(3 * Math.cos(k * 2.3)) : 0;
    const gain = defects.exposure ? 1 + 0.1 * Math.sin(k * 1.1) : 1;
    const M = cv.getRotationMatrix2D(new cv.Point(W / 2, H / 2), 0, s);
    M.data64F[2] += dx;
    M.data64F[5] += dy;
    const warped = new cv.Mat();
    cv.warpAffine(slice, warped, M, new cv.Size(W, H), cv.INTER_LINEAR, cv.BORDER_REFLECT);
    const frame = new cv.Mat();
    warped.convertTo(frame, cv.CV_8UC3, gain);
    M.delete(); slice.delete(); warped.delete();
    frames.push(frame);
  }
  blurred.forEach((m) => m.delete());
  return frames;
}

/** Mean absolute error vs the sharp truth over a rectangle. */
function regionError(out: Mat, truth: Mat, x0: number, y0: number, x1: number, y1: number): number {
  const o8 = new cv.Mat();
  out.convertTo(o8, cv.CV_8UC3);
  let s = 0;
  let c = 0;
  for (let y = y0; y < y1; y++)
    for (let x = x0; x < x1; x++) {
      const i = (y * W + x) * 3;
      for (let ch = 0; ch < 3; ch++) { s += Math.abs(o8.data[i + ch] - truth.data[i + ch]); c++; }
    }
  o8.delete();
  return s / c;
}

function meanLuma(m: Mat): number {
  const s = cv.mean(m);
  return 0.299 * s[0] + 0.587 * s[1] + 0.114 * s[2];
}

async function fuse(frames: Mat[], align: boolean, method: FocusMethod = "detail"): Promise<Mat> {
  const copies = frames.map((f) => { const m = new cv.Mat(); f.copyTo(m); return m; });
  return focusStack(cv, (i) => Promise.resolve(copies[i]), N, { align, method, contrastRadius: 15 });
}

test("a still, evenly exposed stack fuses close to the all-in-focus truth", async () => {
  const sharp = makeSharp();
  const frames = makeStack(sharp, { breathing: false, drift: false, exposure: false });
  const out = await fuse(frames, false);
  const centre = regionError(out, sharp, 30, 30, W - 30, H - 30);
  assert.ok(centre < 12, `centre error ${centre.toFixed(2)} < 12`);
  out.delete(); sharp.delete(); frames.forEach((m) => m.delete());
});

/** The stack re-registered with the EXACT generating transforms — the floor
 *  any aligner can reach on this texture (resampling costs a little on
 *  nearest-neighbour blocks). */
function idealAligned(frames: Mat[]): Mat[] {
  return frames.map((f, k) => {
    const s = 1 + 0.008 * (k - REF);
    const dx = Math.round(3 * Math.sin(k * 1.7));
    const dy = Math.round(3 * Math.cos(k * 2.3));
    const M = cv.getRotationMatrix2D(new cv.Point(W / 2, H / 2), 0, s);
    M.data64F[2] += dx;
    M.data64F[5] += dy;
    const inv = new cv.Mat();
    cv.invertAffineTransform(M, inv);
    const out = new cv.Mat();
    cv.warpAffine(f, out, inv, new cv.Size(W, H), cv.INTER_LINEAR, cv.BORDER_REFLECT);
    M.delete(); inv.delete();
    return out;
  });
}

test("auto-align absorbs focus breathing and handheld drift without warping or dark borders", async () => {
  const sharp = makeSharp();
  const frames = makeStack(sharp, { breathing: true, drift: true, exposure: false });
  const unaligned = await fuse(frames, false);
  const aligned = await fuse(frames, true);
  const idealFrames = idealAligned(frames);
  const ideal = await fuse(idealFrames, false);
  const errUnaligned = regionError(unaligned, sharp, 30, 30, W - 30, H - 30);
  const errAligned = regionError(aligned, sharp, 30, 30, W - 30, H - 30);
  const errIdeal = regionError(ideal, sharp, 30, 30, W - 30, H - 30);
  assert.ok(errUnaligned > 20, `misregistration visibly smears the fuse (${errUnaligned.toFixed(1)})`);
  // Depth-varying defocus skews edge profiles asymmetrically, so even a dense
  // registration lands a fraction of a pixel off on this texture; a few
  // levels above the exact-transform floor is that residual, not a warp.
  assert.ok(
    errAligned < errIdeal + 4,
    `aligned centre error ${errAligned.toFixed(2)} within 4 of the exact-transform floor ${errIdeal.toFixed(2)}`,
  );
  // The warped frames' borders must not darken or smear the edges of the
  // result: the outer 12 px strips stay as accurate as the interior.
  const top = regionError(aligned, sharp, 0, 0, W, 12);
  const left = regionError(aligned, sharp, 0, 0, 12, H);
  assert.ok(top < errAligned + 6 && left < errAligned + 6, `borders intact (top ${top.toFixed(1)}, left ${left.toFixed(1)} vs centre ${errAligned.toFixed(1)})`);
  unaligned.delete(); aligned.delete(); ideal.delete(); sharp.delete();
  frames.forEach((m) => m.delete()); idealFrames.forEach((m) => m.delete());
});

test("exposure drift between slices is normalized to the reference frame", async () => {
  const sharp = makeSharp();
  const frames = makeStack(sharp, { breathing: false, drift: false, exposure: true });
  const refMean = meanLuma(frames[REF]);
  for (const method of ["detail", "smooth"] as const) {
    const out = await fuse(frames, true, method);
    const outMean = meanLuma(out);
    assert.ok(
      Math.abs(outMean - refMean) / refMean < 0.02,
      `${method}: fused brightness ${outMean.toFixed(1)} tracks the reference ${refMean.toFixed(1)}`,
    );
    out.delete();
  }
  sharp.delete(); frames.forEach((m) => m.delete());
});
