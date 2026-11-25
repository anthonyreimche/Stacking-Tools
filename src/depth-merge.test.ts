// The merges on 16-bit frames. A 16UC3 frame must land on the pipeline's
// 0..255 scale with its extra bits intact (float frames of the same data are the
// reference), and the 8-bit-only steps must read a proxy at the frame's true
// level and hand their masks, curves and transforms back to the 16-bit data.

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV, Mat } from "./cv.ts";
import { toGray } from "./align.ts";
import { focusStack, type FocusMethod } from "./focus.ts";
import { hdrMerge, mergeRadianceLinear, fuseExposures } from "./hdr.ts";
import { stitchPanorama } from "./pano.ts";
import { stitchCylindrical, type CylFrameSource } from "./pano-cyl.ts";
import { correctPixels, lumaTable, type FrameCorrection } from "./photometry.ts";
import { toFloat255 } from "./depth.ts";

const require = createRequire(import.meta.url);
let cv: CV;

test.before(async () => {
  const loaded: unknown = require("@techstark/opencv-js");
  const mod = (typeof loaded === "function" ? loaded({}) : loaded) as CV & PromiseLike<CV>;
  cv = await new Promise<CV>((resolve) => {
    if (typeof mod.Mat === "function") return resolve(mod);
    if (typeof mod.then === "function") return void mod.then(resolve);
    mod.onRuntimeInitialized = () => resolve(mod);
  });
});

function mat16(w: number, h: number, fill: (x: number, y: number, c: number) => number): Mat {
  const m = new cv.Mat(h, w, cv.CV_16UC3);
  const d = m.data16U;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 3; c++) d[(y * w + x) * 3 + c] = Math.min(65535, Math.max(0, Math.round(fill(x, y, c))));
  return m;
}

function copy(m: Mat): Mat {
  const out = new cv.Mat();
  m.copyTo(out);
  return out;
}

/** Largest |a − b| over two float Mats of one size. */
function maxDiff(a: Mat, b: Mat): number {
  const x = a.data32F;
  const y = b.data32F;
  let worst = 0;
  for (let i = 0; i < x.length; i++) worst = Math.max(worst, Math.abs(x[i] - y[i]));
  return worst;
}

function mean(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s / a.length;
}

/** Random-block texture with a fine 16-bit ramp on top — detail an 8-bit
 *  frame can't carry. */
function texture16(w: number, h: number, seed: number, block = 4): Mat {
  let s = seed;
  const rnd = () => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  const bw = Math.ceil(w / block);
  const bh = Math.ceil(h / block);
  const blocks = Array.from({ length: bw * bh * 3 }, () => 4000 + rnd() * 50000);
  return mat16(w, h, (x, y, c) => blocks[((((y / block) | 0) * bw + ((x / block) | 0)) * 3) + c] + x * 0.9 + y * 0.7);
}

test("toGray reads a 16-bit frame at its level, not saturated", () => {
  const m = new cv.Mat(2, 2, cv.CV_16UC3, new cv.Scalar(40000, 40000, 40000));
  const g = toGray(cv, m);
  assert.equal(g.type(), cv.CV_8UC1);
  assert.equal(g.data[0], Math.round(40000 / 257));
  m.delete();
  g.delete();
});

for (const method of ["detail", "smooth"] as FocusMethod[]) {
  test(`focus (${method}) keeps a 16-bit frame's sub-8-bit levels`, async () => {
    const src = mat16(64, 48, (x, y, c) => 12000 + x * 301 + y * 97 + c * 1000);
    const want = toFloat255(cv, src);
    const hero = await focusStack(cv, () => Promise.resolve(copy(src)), 3, {
      align: false,
      method,
      contrastRadius: 15,
    });
    assert.equal(hero.type(), cv.CV_32FC3);
    const err = maxDiff(hero, want);
    assert.ok(err < 0.02, `max error ${err.toFixed(4)} on the 0..255 scale`);
    for (const m of [src, want, hero]) m.delete();
  });
}

/** 1 MB blocks the wasm heap can still hand out (fills it, then frees). */
function freeHeapMB(): number {
  const blocks: Mat[] = [];
  try {
    for (;;) blocks.push(new cv.Mat(1024, 1024, cv.CV_8UC1));
  } catch {
    // heap full
  }
  for (const b of blocks) b.delete();
  return blocks.length;
}

test("focus fusion returns every byte it takes, however deep the stack", async () => {
  const src = texture16(400, 300, 5);
  const fuse = async (n: number) => {
    const hero = await focusStack(cv, () => Promise.resolve(copy(src)), n, {
      align: false,
      method: "detail",
      contrastRadius: 15,
    });
    hero.delete();
    return freeHeapMB();
  };
  // Each run (and each probe) holds back a few MB whatever its depth; a leak
  // in the per-frame fold grows with the frame count (~2 MB a frame here).
  const start = await fuse(2);
  const afterShort = await fuse(2);
  const afterDeep = await fuse(12);
  const shortLoss = start - afterShort;
  const deepLoss = afterShort - afterDeep;
  assert.ok(deepLoss - shortLoss <= 2, `12 frames held ${deepLoss} MB, 2 frames ${shortLoss} MB`);
  src.delete();
});

function bracket16(): Mat[] {
  const scene = texture16(80, 60, 77);
  const out = [0.35, 1, 2.8].map((k) => {
    const f = new cv.Mat();
    scene.convertTo(f, cv.CV_16UC3, k);
    return f;
  });
  scene.delete();
  return out;
}

/** OpenCV's MergeMertens (weights 1, 1, 1) on 0..255 frames, scaled to 0..255. */
function referenceMertens(frames: Mat[]): Mat {
  const vec = new cv.MatVector();
  for (const f of frames) vec.push_back(f);
  const merge = new cv.MergeMertens(1, 1, 1);
  const out = new cv.Mat();
  const times = new cv.Mat(frames.length, 1, cv.CV_32F, new cv.Scalar(1));
  const resp = new cv.Mat();
  merge.process(vec, out, times, resp);
  const scaled = new cv.Mat();
  out.convertTo(scaled, cv.CV_32FC3, 255);
  for (const m of [out, times, resp]) m.delete();
  merge.delete?.();
  vec.delete();
  return scaled;
}

for (const [w, h] of [[97, 61], [64, 64]]) {
  test(`frame-by-frame exposure fusion matches OpenCV's MergeMertens (${w}×${h})`, () => {
    const scene = texture16(w, h, 31, 3);
    const frames16 = [0.3, 1, 2.6].map((k) => {
      const f = new cv.Mat();
      scene.convertTo(f, cv.CV_16UC3, k);
      return f;
    });
    const floats = frames16.map((f) => toFloat255(cv, f));
    const eights = frames16.map((f) => {
      const o = new cv.Mat();
      f.convertTo(o, cv.CV_8UC3, 1 / 257);
      return o;
    });
    for (const [label, frames, reference] of [
      ["8-bit", eights, eights],
      ["float", floats, floats],
      ["16-bit", frames16, floats],
    ] as const) {
      const want = referenceMertens([...reference]);
      const got = fuseExposures(cv, [...frames]);
      assert.equal(got.type(), cv.CV_32FC3);
      const err = maxDiff(got, want);
      assert.ok(err < 2e-3, `${label}: max difference ${err.toExponential(2)} on the 0..255 scale`);
      want.delete();
      got.delete();
    }
    for (const m of [scene, ...frames16, ...floats, ...eights]) m.delete();
  });
}

test("an HDR merge told to release its frames frees each one once it has what it needs", async () => {
  const frames = bracket16();
  const out = await hdrMerge(cv, frames, {
    align: true,
    method: "fusion",
    tonemap: "reinhard",
    exposureTimes: [0.35, 1, 2.8],
    release: true,
  });
  assert.ok(frames.every((f) => f.isDeleted()), "inputs freed");
  assert.equal(out.type(), cv.CV_32FC3);
  out.delete();
});

test("HDR fusion of 16-bit frames matches the fusion of the same data in float", async () => {
  const frames = bracket16();
  const floats = frames.map((f) => toFloat255(cv, f));
  const opts = { align: false, method: "fusion" as const, tonemap: "reinhard" as const, exposureTimes: [0.35, 1, 2.8] };
  const fromFloat = await hdrMerge(cv, floats, opts);
  const from16 = await hdrMerge(cv, frames, opts);
  const err = maxDiff(from16, fromFloat);
  assert.ok(err < 0.01, `max error ${err.toFixed(4)}`);
  for (const m of [...frames, ...floats, fromFloat, from16]) m.delete();
});

test("HDR deghost hands its 8-bit motion mask back to the 16-bit frames", async () => {
  const W = 160;
  const H = 120;
  const base = texture16(W, H, 424242); // the bright, clean reference exposure
  // The dark exposure carries a nonlinear tone curve, as real renders do.
  const mkDark = () => mat16(W, H, (x, y, c) => 65535 * Math.pow(base.data16U[(y * W + x) * 3 + c] / 65535, 1.15) * 0.6);
  const darkClean = mkDark();
  const darkGhost = mkDark();
  const square = { x: 44, y: 40, w: 32, h: 32 };
  for (let y = square.y; y < square.y + square.h; y++)
    for (let x = square.x; x < square.x + square.w; x++)
      darkGhost.data16U.set([200 * 257, 70 * 257, 50 * 257], (y * W + x) * 3);

  const opts = { align: false, method: "fusion" as const, tonemap: "reinhard" as const };
  const baseline = await hdrMerge(cv, [darkClean, base], { ...opts, deghost: "off" });
  const ghosted = await hdrMerge(cv, [darkGhost, base], { ...opts, deghost: "off" });
  const deghosted = await hdrMerge(cv, [darkGhost, base], { ...opts, deghost: "high" });
  const floats = [darkGhost, base].map((f) => toFloat255(cv, f));
  const fromFloat = await hdrMerge(cv, floats, { ...opts, deghost: "high" });

  const regionDiff = (a: Mat, b: Mat, x0: number, y0: number, w: number, h: number) => {
    let s = 0;
    for (let y = y0; y < y0 + h; y++)
      for (let x = x0; x < x0 + w; x++)
        for (let c = 0; c < 3; c++) s += Math.abs(a.data32F[(y * W + x) * 3 + c] - b.data32F[(y * W + x) * 3 + c]);
    return s / (w * h * 3);
  };
  const ghostErr = regionDiff(ghosted, baseline, square.x, square.y, square.w, square.h);
  const cleanErr = regionDiff(deghosted, baseline, square.x, square.y, square.w, square.h);
  assert.ok(ghostErr > 5, `without deghost the subject leaks through (${ghostErr.toFixed(1)})`);
  assert.ok(cleanErr < ghostErr / 2, `deghost removes most of it (${cleanErr.toFixed(1)} vs ${ghostErr.toFixed(1)})`);
  const still = regionDiff(deghosted, ghosted, 100, 70, 40, 40);
  assert.ok(still < 2, `static regions untouched (${still.toFixed(2)})`);
  // The 16-bit frames' grey proxies can round a level apart from the float
  // frames', flipping the odd pixel at the motion threshold; on the whole the
  // two merges agree.
  const whole = regionDiff(deghosted, fromFloat, 0, 0, W, H);
  assert.ok(whole < 0.5, `16-bit vs float mean difference ${whole.toFixed(3)}`);
  for (const m of [base, darkClean, darkGhost, baseline, ghosted, deghosted, ...floats, fromFloat]) m.delete();
});

test("16-bit radiance merge agrees with OpenCV's Debevec merge on 8-bit codes", () => {
  const w = 37;
  const h = 11;
  const times = [1 / 8, 1 / 2, 2];
  let s = 99;
  const rnd = () => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  const frames8 = times.map(() => {
    const m = new cv.Mat(h, w, cv.CV_8UC3);
    for (let i = 0; i < m.data.length; i++) m.data[i] = Math.floor(rnd() * 256);
    return m;
  });
  const response = new cv.Mat(256, 1, cv.CV_32FC3);
  for (let z = 0; z < 256; z++)
    for (let c = 0; c < 3; c++) response.data32F[z * 3 + c] = Math.pow((z + 1) / 256, 2.2 + 0.1 * c);
  const timesMat = cv.matFromArray(times.length, 1, cv.CV_32F, times);
  const vec = new cv.MatVector();
  for (const f of frames8) vec.push_back(f);
  const merge = new cv.MergeDebevec();
  const expected = new cv.Mat();
  merge.process(vec, expected, timesMat, response);

  const frames16 = frames8.map((f) => Uint16Array.from(f.data, (v) => v * 257));
  const got = mergeRadianceLinear(frames16, 1 / 257, response.data32F, times);
  const e = expected.data32F;
  let compared = 0;
  for (let i = 0; i < e.length; i++) {
    if (!isFinite(e[i])) continue;
    compared++;
    assert.ok(Math.abs(got[i] - e[i]) <= 1e-4 * Math.abs(e[i]) + 1e-7, `sample ${i}: ${got[i]} vs ${e[i]}`);
  }
  assert.ok(compared > e.length * 0.9);
  for (const m of [...frames8, response, timesMat, expected]) m.delete();
  vec.delete();
});

test("16-bit radiance merge interpolates the response between 8-bit codes", () => {
  const response = new Float32Array(256 * 3);
  for (let z = 0; z < 256; z++) response.fill((z + 1) / 256, z * 3, z * 3 + 3);
  const v = 100 * 257 + 128; // half a code above 100
  const got = mergeRadianceLinear([new Uint16Array([v, v, v])], 1 / 257, response, [1]);
  const z = v / 257;
  const want = Math.exp(Math.log(101 / 256) * (101 - z) + Math.log(102 / 256) * (z - 100));
  assert.ok(Math.abs(got[0] - want) < 1e-6, `${got[0]} vs ${want}`);
});

test("planar panorama of 16-bit frames comes out on the 0..255 scale", async () => {
  const scene = texture16(400, 240, 987654321);
  const leftRoi = scene.roi(new cv.Rect(0, 0, 250, 240));
  const rightRoi = scene.roi(new cv.Rect(150, 0, 250, 240));
  const left = copy(leftRoi);
  const right = copy(rightRoi);
  leftRoi.delete();
  rightRoi.delete();
  const out = await stitchPanorama(cv, [left, right], { blend: "multiband", seams: true, maxCanvasMP: 100 });
  const sceneMean = mean(scene.data16U) / 257;
  const outMean = mean(out.data32F);
  assert.ok(Math.abs(outMean - sceneMean) < 3, `mean ${outMean.toFixed(2)} vs scene ${sceneMean.toFixed(2)}`);
  for (const m of [scene, left, right, out]) m.delete();
});

test("photometric correction reads 16-bit samples on the 0..255 scale", () => {
  const fc: FrameCorrection = {
    table: lumaTable({ a: Math.log(0.18) + 0.1, b: 0.95, c: 0.02 }),
    gain: [1.05, 1, 0.93],
    vignette: { a: -0.2, b: 0.05 },
  };
  const rgb8 = new Uint8Array([10, 20, 30, 120, 130, 140, 250, 240, 200, 0, 0, 0]);
  const radius = new Float32Array([0.1, 0.5, 0.9, 0.3]);
  const want = correctPixels(rgb8, radius, fc);
  const got = correctPixels(Uint16Array.from(rgb8, (v) => v * 257), radius, fc, 1 / 257);
  for (let i = 0; i < want.length; i++) assert.ok(Math.abs(got[i] - want[i]) < 1e-3, `sample ${i}: ${got[i]} vs ${want[i]}`);
});

test("cylindrical strips from 16-bit sources match a float run of the same data", async () => {
  const TW = 900;
  const TH = 240;
  let seed = 24681357;
  const rnd = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  const low = new cv.Mat(TH / 4, TW / 4, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i++) low.data[i] = (rnd() * 256) | 0;
  const tex = new cv.Mat();
  cv.resize(low, tex, new cv.Size(TW, TH), 0, 0, cv.INTER_NEAREST);
  low.delete();
  const FW = 320;
  const FH = 200;
  const f = 300;
  const frames8 = [-150, 0, 150].map((du) => {
    const mapX = new cv.Mat(FH, FW, cv.CV_32FC1);
    const mapY = new cv.Mat(FH, FW, cv.CV_32FC1);
    for (let r = 0; r < FH; r++)
      for (let c = 0; c < FW; c++) {
        const x = c - FW / 2;
        const y = r - FH / 2;
        mapX.data32F[r * FW + c] = f * Math.atan(x / f) + du + TW / 2;
        mapY.data32F[r * FW + c] = (f * y) / Math.sqrt(x * x + f * f) + TH / 2;
      }
    const frame = new cv.Mat();
    cv.remap(tex, frame, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
    mapX.delete();
    mapY.delete();
    return frame;
  });
  tex.delete();
  const frames16 = frames8.map((m) => {
    const o = new cv.Mat();
    m.convertTo(o, cv.CV_16UC3, 257);
    return o;
  });

  const run = async (full: Mat[]) => {
    const sources: CylFrameSource[] = full.map((frame, i) => ({
      width: FW,
      height: FH,
      focal35: (f / FW) * 36,
      decodeRows: (sy: number, sh: number) => {
        const roi = frame.roi(new cv.Rect(0, sy, FW, sh));
        const out = copy(roi);
        roi.delete();
        return Promise.resolve(out);
      },
      decodeSmall: () => Promise.resolve(copy(frames8[i])),
    }));
    const rows: { y: number; data: Uint16Array }[] = [];
    const size = await stitchCylindrical(cv, sources, {
      nfeatures: 3000,
      straighten: true,
      seams: true,
      memoryBudget: 20e6,
      emitStrip: (y, _h, _w, data) => rows.push({ y, data }),
    });
    const all = new Uint16Array(size.canvasW * size.canvasH * 3);
    for (const r of rows) all.set(r.data, r.y * size.canvasW * 3);
    return { ...size, all };
  };
  // decodeSmall hands both runs the same 8-bit proxies, so the geometry,
  // photometry and seams are shared and only the strip pixels differ in type.
  const floats = frames16.map((m) => toFloat255(cv, m));
  const a = await run(floats);
  const b = await run(frames16);
  assert.equal(b.canvasW, a.canvasW);
  assert.equal(b.canvasH, a.canvasH);
  let worst = 0;
  for (let i = 0; i < a.all.length; i++) worst = Math.max(worst, Math.abs(a.all[i] - b.all[i]));
  assert.ok(worst <= 2, `largest 16-bit difference ${worst}`);
  for (const m of [...frames8, ...frames16, ...floats]) m.delete();
});
