// Frame bit depth: the area resampler the loader shrinks renders with, the
// scale onto the pipeline's 0..255 range, the 8-bit proxy, and the loader that
// turns a 16-bit PNG render into a 16UC3 frame without a canvas.

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV } from "./cv.ts";
import { resampleArea, toFloat255, to8BitProxy, rgb16ToMat } from "./depth.ts";
import { loadFrame16, decodeSourceRegion } from "./io.ts";
import { encodePng, pseudoRandom } from "./png-encode.test.ts";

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

test("area resampling averages whole blocks exactly", () => {
  // 4×2 RGB → 2×1: each output pixel is the mean of a 2×2 block.
  const src = new Uint16Array([
    0, 10, 20, 400, 410, 420, 1000, 0, 0, 3000, 0, 0,
    100, 110, 120, 500, 510, 520, 5000, 0, 0, 7000, 0, 0,
  ]);
  const out = resampleArea(src, 4, 2, 2, 1);
  assert.deepEqual(Array.from(out), [250, 260, 270, 4000, 0, 0]);
});

test("area resampling keeps the mean across fractional footprints", () => {
  const sw = 7;
  const sh = 5;
  const src = new Uint16Array(pseudoRandom(sw * sh * 3, 65535, 21));
  const out = resampleArea(src, sw, sh, 3, 2);
  const mean = (a: ArrayLike<number>, c: number) => {
    let s = 0;
    for (let i = c; i < a.length; i += 3) s += a[i];
    return s / (a.length / 3);
  };
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(mean(out, c) - mean(src, c)) < 1, `channel ${c}`);
  assert.deepEqual(Array.from(resampleArea(src, sw, sh, sw, sh)), Array.from(src));
});

test("16-bit frames reach the 0..255 float scale and the 8-bit proxy at their true level", () => {
  const m = rgb16ToMat(cv, new Uint16Array([0, 257, 32768, 65535, 1000, 40000]), 2, 1);
  assert.equal(m.type(), cv.CV_16UC3);
  const f = toFloat255(cv, m);
  assert.equal(f.type(), cv.CV_32FC3);
  const want = [0, 1, 32768 / 257, 255, 1000 / 257, 40000 / 257];
  want.forEach((v, i) => assert.ok(Math.abs(f.data32F[i] - v) < 1e-3, `float ${i}: ${f.data32F[i]} vs ${v}`));
  const g = toFloat255(cv, m, 0.5);
  assert.ok(Math.abs(g.data32F[3] - 127.5) < 1e-3);
  const p = to8BitProxy(cv, m);
  assert.equal(p.type(), cv.CV_8UC3);
  assert.deepEqual(Array.from(p.data), want.map(Math.round));
  // 8-bit frames pass through at their own scale.
  const m8 = new cv.Mat(1, 1, cv.CV_8UC3, new cv.Scalar(10, 20, 30));
  const f8 = toFloat255(cv, m8);
  assert.deepEqual(Array.from(f8.data32F), [10, 20, 30]);
  for (const x of [m, f, g, p, m8, f8]) x.delete();
});

test("a 16-bit PNG render loads as a 16UC3 frame with every bit, capped by area resampling", async () => {
  const width = 12;
  const height = 8;
  const samples = pseudoRandom(width * height * 3, 65535, 9);
  const blob = new Blob([encodePng({ width, height, bitDepth: 16, colourType: 2, samples, filters: [1, 2, 4] })]);

  const full = await loadFrame16(cv, blob, 0);
  assert.equal(full.type(), cv.CV_16UC3);
  assert.equal(full.cols, width);
  assert.equal(full.rows, height);
  assert.deepEqual(Array.from(full.data16U), samples);
  full.delete();

  const capped = await loadFrame16(cv, blob, 6);
  assert.equal(capped.cols, 6);
  assert.equal(capped.rows, 4);
  assert.deepEqual(Array.from(capped.data16U), Array.from(resampleArea(new Uint16Array(samples), width, height, 6, 4)));
  capped.delete();
});

test("a band of a render decodes at working scale", async () => {
  const width = 8;
  const height = 8;
  const samples = pseudoRandom(width * height * 3, 65535, 4);
  const blob = new Blob([encodePng({ width, height, bitDepth: 16, colourType: 2, samples, filters: [3] })]);
  // Rows 2..5 of the full frame, shrunk to 4×2.
  const band = await decodeSourceRegion(cv, blob, 2, 4, 4, 2);
  assert.equal(band.type(), cv.CV_16UC3);
  const rows = new Uint16Array(samples.slice(2 * width * 3, 6 * width * 3));
  assert.deepEqual(Array.from(band.data16U), Array.from(resampleArea(rows, width, 4, 4, 2)));
  band.delete();
});
