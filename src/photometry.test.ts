// Photometric model tests — pure typed arrays, no OpenCV. The model must be
// faithful where the data is consistent (identity), recover the per-frame
// response, exposure and shared vignetting it is built for, shrug off
// outliers (moving subjects in an overlap), and never invent colour.

import test from "node:test";
import assert from "node:assert/strict";
import {
  fitPhotometry,
  fitChannelGains,
  lumaTable,
  vignetteFactor,
  type PhotoSample,
} from "./photometry.ts";

/** Deterministic scene luma in 0..1 (log-uniform over ~5 stops). */
function sceneLuma(rnd: () => number): number {
  return Math.exp(Math.log(0.03) + rnd() * (Math.log(0.95) - Math.log(0.03)));
}

function lcg(seed: number): () => number {
  return () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
}

interface FrameTruth {
  gain: number; // encoded-domain multiplier
  gamma: number; // encoded-domain power
  wb: [number, number, number]; // per-channel multipliers
}

/** Encoded luma a frame records for scene luma `L` at source radius `r`. */
function encode(L: number, r: number, f: FrameTruth, vig: { a: number; b: number }): number {
  const v = 1 + vig.a * r * r + vig.b * r ** 4;
  return 255 * Math.pow(Math.min(1, f.gain * v * L), f.gamma);
}

/** Overlap samples between adjacent frames of an n-frame row. */
function makeSamples(
  n: number,
  truths: FrameTruth[],
  vig: { a: number; b: number },
  perPair = 3000,
  outlierFraction = 0,
  seed = 7,
): PhotoSample[] {
  const rnd = lcg(seed);
  const out: PhotoSample[] = [];
  for (let i = 0; i + 1 < n; i++)
    for (let k = 0; k < perPair; k++) {
      const L = sceneLuma(rnd);
      // The overlap sits at the right edge of frame i and the left edge of
      // frame i+1: radii sweep opposite ways across it.
      const t = rnd();
      const ri = 0.45 + 0.55 * t;
      const rj = 1 - 0.55 * t;
      const outlier = rnd() < outlierFraction;
      const li = encode(L, ri, truths[i], vig);
      const lj = encode(outlier ? L * (0.3 + rnd()) : L, rj, truths[i + 1], vig);
      if (li < 6 || li > 250 || lj < 6 || lj > 250) continue;
      const ci: [number, number, number] = [li * truths[i].wb[0], li * truths[i].wb[1], li * truths[i].wb[2]];
      const cj: [number, number, number] = [lj * truths[i + 1].wb[0], lj * truths[i + 1].wb[1], lj * truths[i + 1].wb[2]];
      out.push({ i, j: i + 1, li, lj, ri, rj, ci, cj });
    }
  return out;
}

/** Frame `i` corrected to the reference rendition: luma table × vignetting. */
function corrected(model: ReturnType<typeof fitPhotometry>, i: number, l: number, r: number): number {
  const t = lumaTable(model.curves[i]);
  const k = Math.min(255, Math.max(0, l));
  const lo = Math.floor(k);
  const f = k - lo;
  const mapped = t[lo] * (1 - f) + t[Math.min(255, lo + 1)] * f;
  return mapped * vignetteFactor(model.vignette, r);
}

const NEUTRAL: [number, number, number] = [1, 1, 1];

test("identical photometry fits to the identity — no invented curves, vignetting or colour", () => {
  const n = 5;
  const truths: FrameTruth[] = Array.from({ length: n }, () => ({ gain: 1, gamma: 1, wb: NEUTRAL }));
  const samples = makeSamples(n, truths, { a: 0, b: 0 });
  const model = fitPhotometry(samples, n, 2, new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    const t = lumaTable(model.curves[i]);
    let worst = 0;
    for (let v = 8; v < 248; v++) worst = Math.max(worst, Math.abs(t[v] - v));
    assert.ok(worst < 1.5, `frame ${i} curve stays identity (worst ${worst.toFixed(2)})`);
  }
  assert.ok(Math.abs(vignetteFactor(model.vignette, 1) - 1) < 0.02, `no vignetting invented (${vignetteFactor(model.vignette, 1).toFixed(3)})`);
  const gains = fitChannelGains(samples, model, n, 2);
  for (const g of gains) for (const v of g) assert.ok(Math.abs(v - 1) < 0.01, `channel gains stay 1 (${v.toFixed(3)})`);
});

test("recovers per-frame exposure + response and the shared vignetting", () => {
  // An auto-exposure sweep (a stop down over the row) with a mild per-frame
  // response drift and a lens that loses 30% at the corner.
  const n = 5;
  const truths: FrameTruth[] = [
    { gain: 1.0, gamma: 1.0, wb: NEUTRAL },
    { gain: 0.85, gamma: 1.05, wb: NEUTRAL },
    { gain: 0.72, gamma: 1.1, wb: NEUTRAL },
    { gain: 0.62, gamma: 1.14, wb: NEUTRAL },
    { gain: 0.5, gamma: 1.2, wb: NEUTRAL },
  ];
  const vig = { a: -0.22, b: -0.08 };
  const samples = makeSamples(n, truths, vig);
  const init = truths.map((t) => truths[2].gain / t.gain);
  const model = fitPhotometry(samples, n, 2, init);
  // Every frame, corrected, must render the SAME scene luma the reference
  // renders — across the whole tonal range and the whole frame radius.
  const rnd = lcg(3);
  let worst = 0;
  for (let k = 0; k < 2000; k++) {
    const L = sceneLuma(rnd);
    const r = rnd();
    const ref = encode(L, 0, truths[2], { a: 0, b: 0 });
    for (let i = 0; i < n; i++) {
      const obs = encode(L, r, truths[i], vig);
      if (obs < 8 || obs > 248 || ref < 8 || ref > 248) continue;
      worst = Math.max(worst, Math.abs(corrected(model, i, obs, r) - ref));
    }
  }
  // Overlaps only sample the outer half of each frame; the interior falloff is
  // an extrapolation, worth a couple of levels at most.
  assert.ok(worst < 5, `corrected frames agree with the reference everywhere (worst ${worst.toFixed(2)} levels)`);
  // The falloff is expressed in the reference frame's encoded domain, i.e.
  // the linear-light falloff raised to the reference response.
  const corner = vignetteFactor(model.vignette, 1);
  const expected = Math.pow(1 + vig.a + vig.b, -truths[2].gamma);
  assert.ok(Math.abs(corner - expected) < 0.05, `vignetting recovered (corner ×${corner.toFixed(3)} vs ${expected.toFixed(3)})`);
});

test("moving subjects in the overlap do not steer the fit", () => {
  const n = 4;
  const truths: FrameTruth[] = Array.from({ length: n }, (_, i) => ({ gain: 1 - 0.1 * i, gamma: 1, wb: NEUTRAL }));
  const clean = fitPhotometry(makeSamples(n, truths, { a: 0, b: 0 }), n, 2, new Array(n).fill(1));
  const dirty = fitPhotometry(makeSamples(n, truths, { a: 0, b: 0 }, 3000, 0.15, 11), n, 2, new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    const a = lumaTable(clean.curves[i]);
    const b = lumaTable(dirty.curves[i]);
    let worst = 0;
    for (let v = 8; v < 248; v++) worst = Math.max(worst, Math.abs(a[v] - b[v]));
    assert.ok(worst < 3, `frame ${i}: 15% outliers move the curve by ${worst.toFixed(2)} levels at most`);
  }
});

test("white-balance drift becomes bounded per-channel gains, chained to the reference", () => {
  const n = 3;
  const truths: FrameTruth[] = [
    { gain: 1, gamma: 1, wb: [1.08, 1, 0.94] },
    { gain: 1, gamma: 1, wb: NEUTRAL },
    { gain: 1, gamma: 1, wb: [0.95, 1, 1.06] },
  ];
  const samples = makeSamples(n, truths, { a: 0, b: 0 });
  const model = fitPhotometry(samples, n, 1, [1, 1, 1]);
  const gains = fitChannelGains(samples, model, n, 1);
  assert.deepEqual(gains[1], [1, 1, 1], "reference untouched");
  for (const i of [0, 2])
    for (let ch = 0; ch < 3; ch++)
      assert.ok(Math.abs(gains[i][ch] * truths[i].wb[ch] - 1) < 0.015, `frame ${i} ch ${ch}: gain ${gains[i][ch].toFixed(3)} undoes ×${truths[i].wb[ch]}`);
});
