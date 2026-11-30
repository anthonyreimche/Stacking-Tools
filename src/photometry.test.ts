// Photometric model tests — pure typed arrays, no OpenCV. The model must be
// faithful where the data is consistent (identity), recover the per-frame
// response, exposure and shared vignetting it is built for, shrug off
// outliers (moving subjects in an overlap), and never invent colour.

import test from "node:test";
import assert from "node:assert/strict";
import {
  fitPhotometry,
  fitChannelGains,
  holdHighlights,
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

test("misregistered overlaps don't flatten the frames away from the reference", () => {
  // Eight hand-held frames, one exposure, one rendering. Swaying trees and
  // parallax mean a sample and its match see slightly different scene points
  // in both frames. Fitted naively, shrinking every non-reference slope
  // shrinks those residuals, so the row away from the reference came out
  // flattened and lifted toward white (green-label 16 mm row: slopes 0.5-0.8).
  const n = 8;
  const mid = n >> 1;
  const truths: FrameTruth[] = Array.from({ length: n }, () => ({ gain: 1, gamma: 1, wb: NEUTRAL }));
  const rnd = lcg(21);
  const jitter = () => Math.exp(0.25 * (rnd() + rnd() + rnd() - 1.5) * 2);
  const samples: PhotoSample[] = [];
  for (let i = 0; i + 1 < n; i++)
    for (let k = 0; k < 3000; k++) {
      const L = sceneLuma(rnd);
      const t = rnd();
      const ri = 0.45 + 0.55 * t;
      const rj = 1 - 0.55 * t;
      const li = encode(L * jitter(), ri, truths[i], { a: 0, b: 0 });
      const lj = encode(L * jitter(), rj, truths[i + 1], { a: 0, b: 0 });
      if (li < 6 || li > 250 || lj < 6 || lj > 250) continue;
      samples.push({ i, j: i + 1, li, lj, ri, rj, ci: [li, li, li], cj: [lj, lj, lj] });
    }
  const model = fitPhotometry(samples, n, mid, new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    const t = lumaTable(model.curves[i]);
    let worst = 0;
    for (let v = 20; v < 235; v++) worst = Math.max(worst, Math.abs(t[v] - v));
    // Clipping at 250 drops the brightest noisy matches, which leaves an
    // exposure drift of a few hundredths of a stop per frame at this noise.
    assert.ok(Math.abs(model.curves[i].b - 1) < 0.05, `frame ${i} keeps its contrast (slope ${model.curves[i].b.toFixed(3)})`);
    assert.ok(worst < 15, `frame ${i} renders like the reference (worst ${worst.toFixed(1)} levels)`);
  }
});

/** Overlap samples where, in the listed pairs, `share` of frame j's matches
 *  see something darker than frame i did: a trunk or branch close to a lens
 *  swung hand-held, so its parallax puts it over different background. */
function occludedSamples(n: number, truths: FrameTruth[], occluded: number[], share: number, seed: number): PhotoSample[] {
  const rnd = lcg(seed);
  const out: PhotoSample[] = [];
  for (let i = 0; i + 1 < n; i++)
    for (let k = 0; k < 3000; k++) {
      const L = sceneLuma(rnd);
      const t = rnd();
      const ri = 0.45 + 0.55 * t;
      const rj = 1 - 0.55 * t;
      const hidden = occluded.includes(i) && rnd() < share;
      const li = encode(L, ri, truths[i], { a: 0, b: 0 });
      const lj = encode(hidden ? L * 0.25 : L, rj, truths[i + 1], { a: 0, b: 0 });
      if (li < 6 || li > 250 || lj < 6 || lj > 250) continue;
      out.push({ i, j: i + 1, li, lj, ri, rj, ci: [li, li, li], cj: [lj, lj, lj] });
    }
  return out;
}

/** The stitcher's seed: each overlap's median luma ratio, chained along the
 *  row and anchored at the reference (estimateExposureGamma). */
function medianSeed(samples: PhotoSample[], n: number, mid: number): number[] {
  const mult = [1];
  for (let i = 0; i + 1 < n; i++) {
    const ratios = samples.filter((s) => s.i === i).map((s) => s.li / s.lj).sort((a, b) => a - b);
    mult.push(mult[i] * ratios[ratios.length >> 1]);
  }
  return mult.map((m) => m / mult[mid]);
}

/** Largest error, in levels, of frame `i` rendered through its fitted curve
 *  against the reference's rendition of the same scene. */
function renderError(model: ReturnType<typeof fitPhotometry>, i: number, truth: FrameTruth, ref: FrameTruth): number {
  const t = lumaTable(model.curves[i]);
  let worst = 0;
  for (let L = 0.03; L < 0.9; L *= 1.05) {
    const obs = encode(L, 0, truth, { a: 0, b: 0 });
    const want = encode(L, 0, ref, { a: 0, b: 0 });
    if (obs < 8 || obs > 248 || want < 8 || want > 248) continue;
    worst = Math.max(worst, Math.abs(t[Math.round(obs)] - want));
  }
  return worst;
}

test("a close trunk in the overlaps doesn't re-expose frames the camera exposed alike", () => {
  // Green-label 16 mm row: one exposure throughout, but a tree trunk metres
  // from the lens darkens more than half of two overlaps. Read as exposure, it
  // lifted half the row 2.5× toward white. The camera's record says the
  // frames match, and the fit must keep to it.
  const n = 8;
  const mid = n >> 1;
  const truths: FrameTruth[] = Array.from({ length: n }, () => ({ gain: 1, gamma: 1, wb: NEUTRAL }));
  const samples = occludedSamples(n, truths, [1, 3], 0.6, 31);
  const model = fitPhotometry(samples, n, mid, medianSeed(samples, n, mid), new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    const worst = renderError(model, i, truths[i], truths[mid]);
    assert.ok(worst < 8, `frame ${i} stays as exposed (worst ${worst.toFixed(1)} levels)`);
  }
});

test("clean overlaps still correct an exposure the camera record doesn't show", () => {
  // One frame was developed half a stop brighter: EXIF can't see a develop
  // edit, the overlaps can, and clean overlaps must win.
  const n = 5;
  const mid = 2;
  const truths: FrameTruth[] = Array.from({ length: n }, (_, i) => ({ gain: i === 3 ? 1.41 : 1, gamma: 1, wb: NEUTRAL }));
  const samples = makeSamples(n, truths, { a: 0, b: 0 });
  const model = fitPhotometry(samples, n, mid, new Array(n).fill(1), new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    const worst = renderError(model, i, truths[i], truths[mid]);
    assert.ok(worst < 8, `frame ${i} matches the reference (worst ${worst.toFixed(1)} levels)`);
  }
});

test("holdHighlights keeps a row shot on auto ISO from lifting bright frames past white", () => {
  // Green-label 16 mm row: auto ISO gave the forest frames 2.3 stops more
  // exposure than the frames of the bright valley. Matched to the forest
  // frame in the middle, the valley frames were lifted 2.3 stops and their
  // sky and hills went white. The whole row moves down together instead: the
  // frames still agree, and the most-lifted frame's white stays white.
  const n = 3;
  const mid = 1;
  const truths: FrameTruth[] = [
    { gain: 0.2, gamma: 1, wb: NEUTRAL },
    { gain: 1, gamma: 1, wb: NEUTRAL },
    { gain: 0.5, gamma: 1, wb: NEUTRAL },
  ];
  const samples = makeSamples(n, truths, { a: 0, b: 0 });
  const model = holdHighlights(fitPhotometry(samples, n, mid, truths.map((t) => 1 / t.gain)));
  const tables = model.curves.map(lumaTable);
  for (let i = 0; i < n; i++) assert.ok(tables[i][250] <= 252, `frame ${i}: white stays white (250 → ${tables[i][250].toFixed(1)})`);
  assert.ok(tables[0][250] > 235, `the most-lifted frame's white reaches white (${tables[0][250].toFixed(1)})`);
  for (let L = 0.03; L < 0.2; L *= 1.1) {
    const seen = truths.map((t, i) => tables[i][Math.round(encode(L, 0, t, { a: 0, b: 0 }))]);
    assert.ok(Math.max(...seen) - Math.min(...seen) < 4, `frames still agree at L=${L.toFixed(3)} (${seen.map((v) => v.toFixed(1)).join(", ")})`);
  }
});

test("holdHighlights leaves a row nothing was lifted in alone", () => {
  const n = 3;
  const truths: FrameTruth[] = [
    { gain: 1, gamma: 1, wb: NEUTRAL },
    { gain: 1, gamma: 1, wb: NEUTRAL },
    { gain: 1.6, gamma: 1, wb: NEUTRAL },
  ];
  const fitted = fitPhotometry(makeSamples(n, truths, { a: 0, b: 0 }), n, 1, truths.map((t) => 1 / t.gain));
  const held = holdHighlights(fitted);
  for (let i = 0; i < n; i++) assert.deepEqual(held.curves[i], fitted.curves[i]);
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
