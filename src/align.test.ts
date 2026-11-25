// Alignment primitives against the real OpenCV build: intensity-based ECC
// affine registration (what focus slices need — feature matching collapses on
// defocused frames) and brightness-normalized feature detection (what
// exposure-swept panoramas need).

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV, Mat } from "./cv.ts";
import { toGray, homographyBetween, alignAffineECC, normalizeForFeatures } from "./align.ts";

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

/** Feature-rich base image (nearest-upscaled random blocks). */
function richBase(w: number, h: number, seed = 424242): Mat {
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new cv.Mat((h / 4) | 0, (w / 4) | 0, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i++) low.data[i] = (rnd() * 256) | 0;
  const out = new cv.Mat();
  cv.resize(low, out, new cv.Size(w, h), 0, 0, cv.INTER_NEAREST);
  low.delete();
  return out;
}

/** Apply a 2×3 affine (src → dst) with reflected borders. */
function warpAffine(src: Mat, m: number[]): Mat {
  const M = new cv.Mat(2, 3, cv.CV_64F);
  M.data64F.set(m);
  const dst = new cv.Mat();
  cv.warpAffine(src, dst, M, new cv.Size(src.cols, src.rows), cv.INTER_LINEAR, cv.BORDER_REFLECT);
  M.delete();
  return dst;
}

/** Largest corner displacement between two 2×3 affines over a w×h frame. */
function cornerError(a: number[], b: number[], w: number, h: number): number {
  let worst = 0;
  for (const [x, y] of [[0, 0], [w, 0], [0, h], [w, h]]) {
    const ex = a[0] * x + a[1] * y + a[2] - (b[0] * x + b[1] * y + b[2]);
    const ey = a[3] * x + a[4] * y + a[5] - (b[3] * x + b[4] * y + b[5]);
    worst = Math.max(worst, Math.hypot(ex, ey));
  }
  return worst;
}

function invertAffine(m: number[]): number[] {
  const det = m[0] * m[4] - m[1] * m[3];
  return [
    m[4] / det, -m[1] / det, (m[1] * m[5] - m[4] * m[2]) / det,
    -m[3] / det, m[0] / det, (m[3] * m[2] - m[0] * m[5]) / det,
  ];
}

test("alignAffineECC recovers scale + rotation + shift between defocused slices", () => {
  // A focus-breathing step: 0.6% scale about the centre, 0.4° roll, a 9 px
  // handheld shift — and the moving frame is BLURRED, the way the next slice
  // of a stack is. ORB homographies fall apart here; ECC must not.
  const W = 480, H = 320;
  const base = richBase(W, H);
  const cx = W / 2, cy = H / 2, s = 1.006, th = (0.4 * Math.PI) / 180;
  const c = s * Math.cos(th), sn = s * Math.sin(th);
  const truth = [c, -sn, cx - c * cx + sn * cy + 9, sn, c, cy - sn * cx - c * cy - 5]; // ref → moving
  const moved = warpAffine(base, truth);
  const movedBlur = new cv.Mat();
  cv.GaussianBlur(moved, movedBlur, new cv.Size(9, 9), 2.5);
  const refGray = toGray(cv, base);
  const movGray = toGray(cv, movedBlur);

  const res = alignAffineECC(cv, refGray, movGray);
  assert.ok(res, "ECC converged");
  // Result maps moving → reference: compare with the inverse of the truth.
  const err = cornerError(res!.M, invertAffine(truth), W, H);
  assert.ok(err < 1.5, `corner error ${err.toFixed(2)} px < 1.5`);
  assert.ok(res!.cc > 0.5, `correlation ${res!.cc.toFixed(3)} is meaningful`);
  [base, moved, movedBlur, refGray, movGray].forEach((m) => m.delete());
});

test("alignAffineECC returns null instead of a bogus transform on unrelated images", () => {
  const a = richBase(200, 150, 1);
  const b = richBase(200, 150, 99);
  const ga = toGray(cv, a), gb = toGray(cv, b);
  const res = alignAffineECC(cv, ga, gb);
  assert.ok(res === null || res.cc < 0.5, "unrelated content is not reported as aligned");
  [a, b, ga, gb].forEach((m) => m.delete());
});

test("normalizeForFeatures keeps feature matches across a 2-stop exposure step", () => {
  // Same scene, one frame at a quarter of the brightness (an auto-exposure
  // sweep): raw ORB loses most matches, CLAHE-normalized greys keep them.
  const W = 400, H = 260;
  const bright = richBase(W, H);
  const dark = new cv.Mat();
  bright.convertTo(dark, cv.CV_8UC3, 0.25);
  const gb = toGray(cv, bright), gd = toGray(cv, dark);
  const raw = homographyBetween(cv, gb, gd, { nfeatures: 3000 });
  const nb = normalizeForFeatures(cv, gb), nd = normalizeForFeatures(cv, gd);
  const norm = homographyBetween(cv, nb, nd, { nfeatures: 3000 });
  assert.ok(norm, "normalized pair matched");
  const rawInliers = raw?.inliers ?? 0;
  assert.ok(norm!.inliers >= 2 * Math.max(rawInliers, 1), `normalized inliers ${norm!.inliers} vs raw ${rawInliers}`);
  assert.ok(norm!.inliers >= 100, `plenty of matches (${norm!.inliers})`);
  raw?.H.delete(); norm!.H.delete();
  [bright, dark, gb, gd, nb, nd].forEach((m) => m.delete());
});
