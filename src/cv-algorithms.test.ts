// Algorithm tests against the REAL OpenCV.js build, loaded in Node. These are the
// substantive checks that the pipelines actually combine pixels correctly —
// pyramid reconstruction, homography recovery, focus selection, HDR fusion and a
// full 2-image panorama — without needing the app.

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV, Mat } from "./cv.ts";
import { buildLaplacian, collapse, pyramidLevels } from "./pyramid.ts";
import { findHomographyRansac } from "./align.ts";
import { focusStack } from "./focus.ts";
import { hdrMerge } from "./hdr.ts";
import { stitchPanorama } from "./pano.ts";

// ── Load OpenCV once for the whole file ──────────────────────────────────────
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

// ── Helpers ──────────────────────────────────────────────────────────────────
function mat8UC3(w: number, h: number, fill: (x: number, y: number) => [number, number, number]): Mat {
  const m = new cv.Mat(h, w, cv.CV_8UC3);
  const d = m.data;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const [r, g, b] = fill(x, y);
      const i = (y * w + x) * 3;
      d[i] = r; d[i + 1] = g; d[i + 2] = b;
    }
  return m;
}

function maxAbsDiff(a: Mat, b: Mat): number {
  const diff = new cv.Mat();
  cv.absdiff(a, b, diff);
  const flat = new cv.Mat();
  diff.convertTo(flat, cv.CV_32F);
  const { maxVal } = cv.minMaxLoc(flat.channels() === 1 ? flat : reduceMax(flat));
  diff.delete(); flat.delete();
  return maxVal;
}
function reduceMax(m: Mat): Mat {
  const ch = new cv.MatVector();
  cv.split(m, ch);
  const out = ch.get(0).clone();
  for (let i = 1; i < ch.size(); i++) cv.max(out, ch.get(i), out);
  for (let i = 0; i < ch.size(); i++) ch.get(i).delete();
  ch.delete();
  return out;
}

/** Mean absolute Laplacian (a sharpness proxy) over a Mat region. */
function sharpness(m: Mat): number {
  const gray = new cv.Mat();
  if (m.channels() >= 3) cv.cvtColor(m, gray, cv.COLOR_RGB2GRAY);
  else m.copyTo(gray);
  const g8 = new cv.Mat();
  gray.convertTo(g8, cv.CV_8U);
  const lap = new cv.Mat();
  cv.Laplacian(g8, lap, cv.CV_32F, 3);
  const absv = new cv.Mat();
  cv.multiply(lap, lap, absv);
  const s = cv.mean(absv)[0];
  gray.delete(); g8.delete(); lap.delete(); absv.delete();
  return s;
}

/** Feature-rich base image (nearest-upscaled random blocks) for alignment tests. */
function richBase(w: number, h: number): Mat {
  let seed = 424242;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new cv.Mat((h / 4) | 0, (w / 4) | 0, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i++) low.data[i] = (rnd() * 256) | 0;
  const out = new cv.Mat();
  cv.resize(low, out, new cv.Size(w, h), 0, 0, cv.INTER_NEAREST);
  low.delete();
  return out;
}

/** Independent copy — Mat.clone() is SHALLOW in this build (shares the buffer). */
function deepCopy(m: Mat): Mat {
  const out = new cv.Mat();
  m.copyTo(out);
  return out;
}

/** Translate a Mat by (tx,ty) with an affine warp (reflected border). */
function shift(src: Mat, tx: number, ty: number): Mat {
  const M = new cv.Mat(2, 3, cv.CV_64F);
  M.data64F.set([1, 0, tx, 0, 1, ty]);
  const dst = new cv.Mat();
  cv.warpAffine(src, dst, M, new cv.Size(src.cols, src.rows), cv.INTER_LINEAR, cv.BORDER_REFLECT);
  M.delete();
  return dst;
}

function checker(x: number, y: number): [number, number, number] {
  const v = ((x >> 1) + (y >> 1)) % 2 ? 255 : 0;
  return [v, v, v];
}
function flat(): [number, number, number] {
  return [128, 128, 128];
}

// ── Tests ────────────────────────────────────────────────────────────────────

test("pyramid build → collapse round-trips", () => {
  const src = new cv.Mat(48, 64, cv.CV_32FC3);
  for (let i = 0; i < src.data32F.length; i++) src.data32F[i] = (i * 37) % 255;
  const levels = pyramidLevels(64, 48);
  const lap = buildLaplacian(cv, src, levels);
  const back = collapse(cv, lap);
  const err = maxAbsDiff(src, back);
  assert.ok(err < 1e-2, `reconstruction error ${err} should be ~0`);
  src.delete(); back.delete();
  for (const m of lap) m.delete();
});

test("findHomographyRansac recovers a known transform", () => {
  // Known homography: translate (+12,-7) with mild scale.
  const H = cv.Mat.eye(3, 3, cv.CV_64F);
  H.data64F[0] = 1.02; H.data64F[2] = 12;
  H.data64F[4] = 0.98; H.data64F[5] = -7;

  const N = 40;
  const src = new cv.Mat(N, 1, cv.CV_32FC2);
  for (let i = 0; i < N; i++) {
    src.data32F[i * 2] = (i * 13) % 200;
    src.data32F[i * 2 + 1] = (i * 29) % 150;
  }
  const dst = new cv.Mat();
  const H32 = new cv.Mat();
  H.convertTo(H32, cv.CV_32F);
  cv.perspectiveTransform(src, dst, H32);

  const est = findHomographyRansac(cv, src, dst, 3);
  assert.ok(est, "homography estimated");
  assert.ok(est!.inliers >= N - 2, `most points are inliers (${est!.inliers}/${N})`);

  // Reproject and check the error is sub-pixel.
  const check = new cv.Mat();
  const est32 = new cv.Mat();
  est!.H.convertTo(est32, cv.CV_32F);
  cv.perspectiveTransform(src, check, est32);
  let maxErr = 0;
  for (let i = 0; i < N; i++) {
    maxErr = Math.max(
      maxErr,
      Math.hypot(check.data32F[i * 2] - dst.data32F[i * 2], check.data32F[i * 2 + 1] - dst.data32F[i * 2 + 1]),
    );
  }
  assert.ok(maxErr < 1.0, `reprojection error ${maxErr} < 1px`);
  src.delete(); dst.delete(); H.delete(); H32.delete(); est!.H.delete(); check.delete(); est32.delete();
});

/** Wrap pre-made Mats as a FrameProvider (each is handed over exactly once). */
function providerOf(mats: Mat[]): (i: number) => Promise<Mat> {
  return (i: number) => Promise.resolve(mats[i]);
}

test("focus stack picks the sharp source in each region", async () => {
  const W = 128, H = 96, half = W >> 1;
  // A: sharp (checker) left, flat right. B: flat left, sharp right.
  const A = mat8UC3(W, H, (x, y) => (x < half ? checker(x, y) : flat()));
  const B = mat8UC3(W, H, (x, y) => (x >= half ? checker(x, y) : flat()));

  const result = await focusStack(cv, providerOf([A, B]), 2, {
    align: false,
    method: "detail",
    contrastRadius: 15,
  });
  const res8 = new cv.Mat();
  result.convertTo(res8, cv.CV_8UC3);

  const leftRect = new cv.Rect(0, 0, half, H);
  const rightRect = new cv.Rect(half, 0, half, H);
  const rl = res8.roi(leftRect), rr = res8.roi(rightRect);
  // Both halves of the result should be sharp (came from the checker source),
  // i.e. clearly sharper than a flat (near-zero-sharpness) region.
  assert.ok(sharpness(rl) > 50, `fused left is sharp (${sharpness(rl).toFixed(0)})`);
  assert.ok(sharpness(rr) > 50, `fused right is sharp (${sharpness(rr).toFixed(0)})`);
  rl.delete(); rr.delete(); res8.delete(); result.delete();
});

test("HDR fusion returns a finite in-range image", async () => {
  const W = 64, H = 64;
  const dark = mat8UC3(W, H, (x) => { const v = (x * 4) >> 2; return [v >> 2, v >> 2, v >> 2]; });
  const mid = mat8UC3(W, H, (x) => { const v = x * 2; return [Math.min(255, v), Math.min(255, v), Math.min(255, v)]; });
  const bright = mat8UC3(W, H, (x) => { const v = 100 + x * 2; return [Math.min(255, v), Math.min(255, v), Math.min(255, v)]; });

  const out = await hdrMerge(cv, [dark, mid, bright], {
    align: false,
    method: "fusion",
    tonemap: "reinhard",
  });
  assert.equal(out.channels(), 3);
  const { minVal, maxVal } = cv.minMaxLoc(reduceMax(out));
  assert.ok(isFinite(minVal) && isFinite(maxVal), "finite output");
  assert.ok(maxVal > 1, "not all black");
  assert.ok(maxVal <= 300, `roughly 0..255 (max ${maxVal.toFixed(1)})`);
  dark.delete(); mid.delete(); bright.delete(); out.delete();
});

test("panorama stitches two overlapping textured frames into a wider image", async () => {
  // Nearest-neighbour-upscaled random blocks: hard corners everywhere and highly
  // distinctive 31px neighbourhoods (low self-similarity) — what ORB needs to match
  // reliably, standing in for a real feature-rich photo.
  const BW = 400, BH = 240;
  let seed = 987654321;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new cv.Mat(BH / 4, BW / 4, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i++) low.data[i] = (rnd() * 256) | 0;
  const baseM = new cv.Mat();
  cv.resize(low, baseM, new cv.Size(BW, BH), 0, 0, cv.INTER_NEAREST);
  low.delete();

  // Two overlapping crops of the same plane (100px overlap → union spans 400px).
  const leftRoi = baseM.roi(new cv.Rect(0, 0, 250, BH));
  const rightRoi = baseM.roi(new cv.Rect(150, 0, 250, BH));
  const left = leftRoi.clone(), right = rightRoi.clone();
  leftRoi.delete(); rightRoi.delete(); baseM.delete();

  const out = await stitchPanorama(cv, [left, right], {
    blend: "multiband",
    maxCanvasMP: 100,
  });
  assert.equal(out.channels(), 3);
  // Stitched width should clearly exceed a single 250px frame (union ≈ 400px).
  assert.ok(out.cols > 300, `panorama wider than one frame (${out.cols}px)`);
  assert.ok(out.rows >= BH - 12 && out.rows <= BH + 12, `height ~preserved (${out.rows})`);
  left.delete(); right.delete(); out.delete();
});

test("planar stitch compensates an EXIF exposure step", async () => {
  // Same plane, right crop shot a gamma-space stop under (AE step). The linear
  // EXIF gain 2^2.2 must restore it — the merged mosaic stays flat.
  const BW = 400, BH = 240;
  const baseM = richBase(BW, BH);
  const leftRoi = baseM.roi(new cv.Rect(0, 0, 250, BH));
  const rightRoi = baseM.roi(new cv.Rect(150, 0, 250, BH));
  const left = leftRoi.clone();
  const right = new cv.Mat();
  rightRoi.convertTo(right, cv.CV_8UC3, 0.5);
  leftRoi.delete(); rightRoi.delete(); baseM.delete();

  const out = await stitchPanorama(cv, [left, right], {
    blend: "multiband",
    exposureGains: [1, Math.pow(2, 2.2)],
    maxCanvasMP: 100,
  });
  const thirds = [0, 1, 2].map((i) => {
    const roi = out.roi(new cv.Rect(Math.round((i * out.cols) / 3) + 4, 8, Math.round(out.cols / 3) - 8, out.rows - 16));
    const m = cv.mean(roi);
    roi.delete();
    return (m[0] + m[1] + m[2]) / 3;
  });
  const spread = (Math.max(...thirds) - Math.min(...thirds)) / Math.max(...thirds);
  assert.ok(spread < 0.12, `mosaic stays flat across the step (${thirds.map((t) => t.toFixed(0)).join(", ")})`);
  left.delete(); right.delete(); out.delete();
});

test("planar stitch auto-crops the black wedges a rotated frame leaves", async () => {
  const BW = 420, BH = 260;
  const baseM = richBase(BW, BH);
  const leftRoi = baseM.roi(new cv.Rect(0, 0, 260, BH));
  const rightRoi = baseM.roi(new cv.Rect(160, 0, 260, BH));
  const left = leftRoi.clone();
  // Rotate the right frame 3° in-plane — its warp back leaves corner wedges.
  const right = new cv.Mat();
  {
    const M = cv.getRotationMatrix2D(new cv.Point(130, BH / 2), 3, 1);
    cv.warpAffine(rightRoi, right, M, new cv.Size(260, BH), cv.INTER_LINEAR, cv.BORDER_REFLECT);
    M.delete();
  }
  leftRoi.delete(); rightRoi.delete(); baseM.delete();

  const out = await stitchPanorama(cv, [left, right], {
    blend: "multiband",
    maxCanvasMP: 100,
  });
  const out8 = new cv.Mat();
  out.convertTo(out8, cv.CV_8UC3);
  let black = 0;
  const d = out8.data;
  for (let p = 0; p < out8.rows * out8.cols; p++)
    if (d[p * 3] + d[p * 3 + 1] + d[p * 3 + 2] < 6) black++;
  const frac = black / (out8.rows * out8.cols);
  assert.ok(frac < 0.002, `no black wedges survive the crop (${(frac * 100).toFixed(2)}%)`);
  left.delete(); right.delete(); out.delete(); out8.delete();
});

test("planar deghost (seams) keeps a moved subject single-sourced", async () => {
  // Same plane, 100px overlap. A saturated red "subject" exists only in the
  // LEFT frame's half of the overlap (it moved between shots). A cross-fade
  // must ghost it at ~half strength; seams must source the region from exactly
  // one frame — either full strength or fully gone, never the ghost between.
  const BW = 400, BH = 240;
  const mkPair = () => {
    const baseM = richBase(BW, BH);
    const l = baseM.roi(new cv.Rect(0, 0, 250, BH));
    const r = baseM.roi(new cv.Rect(150, 0, 250, BH));
    const left = deepCopy(l);
    const right = deepCopy(r);
    l.delete(); r.delete(); baseM.delete();
    const roi = left.roi(new cv.Rect(180, 90, 40, 40)); // overlap-centre in left coords
    roi.setTo(new cv.Scalar(230, 20, 20));
    roi.delete();
    return { left, right };
  };
  const redness = (out: Mat) => {
    // r − g over the subject region, located in canvas coords ≈ base coords.
    const roi = out.roi(new cv.Rect(185, 95, 30, 30));
    const m = cv.mean(roi);
    roi.delete();
    return m[0] - m[1];
  };

  const a = mkPair();
  const blended = await stitchPanorama(cv, [a.left, a.right], { blend: "multiband", maxCanvasMP: 100 });
  const ghost = redness(blended);
  a.left.delete(); a.right.delete(); blended.delete();

  const b = mkPair();
  const seamed = await stitchPanorama(cv, [b.left, b.right], { blend: "multiband", seams: true, maxCanvasMP: 100 });
  const clean = redness(seamed);
  b.left.delete(); b.right.delete(); seamed.delete();

  assert.ok(ghost > 60, `cross-fade shows a half-strength ghost (${ghost.toFixed(0)})`);
  assert.ok(
    clean < ghost * 0.35 || clean > ghost * 1.65,
    `seams pick one source, not the ghost between (${clean.toFixed(0)} vs ghost ${ghost.toFixed(0)})`,
  );
});

test("focus stack with auto-align handles shifted frames", async () => {
  // Same sharp texture, second frame translated a few px — alignment (toGray +
  // ORB homography + warp) should register them and fuse to a sharp result.
  const base = richBase(200, 150);
  const A = base.clone();
  const B = shift(base, 6, -4);
  base.delete();

  const result = await focusStack(cv, providerOf([A, B]), 2, { align: true, method: "detail", contrastRadius: 15 });
  const res8 = new cv.Mat();
  result.convertTo(res8, cv.CV_8UC3);
  assert.equal(res8.cols, 200);
  assert.equal(res8.rows, 150);
  // Away from the empty edges, the fused centre stays sharp (not blurred by a
  // misregistration).
  const c = res8.roi(new cv.Rect(30, 30, 140, 90));
  assert.ok(sharpness(c) > 100, `aligned fuse stays sharp (${sharpness(c).toFixed(0)})`);
  c.delete(); res8.delete(); result.delete();
});

/** Mean per-channel abs difference between two Mats over `rect`. */
function regionMeanDiff(a: Mat, b: Mat, rect: { x: number; y: number; width: number; height: number }): number {
  const r = new cv.Rect(rect.x, rect.y, rect.width, rect.height);
  const ra = a.roi(r), rb = b.roi(r);
  const diff = new cv.Mat();
  cv.absdiff(ra, rb, diff);
  const m = cv.mean(diff);
  ra.delete(); rb.delete(); diff.delete();
  return (m[0] + m[1] + m[2]) / 3;
}

test("HDR deghost replaces subject motion with reference content", async () => {
  const W = 160, H = 120;
  const base = richBase(W, H); // the bright, clean reference exposure
  // The dark exposure goes through a NONLINEAR tone curve (γ 1.15 + 0.6×), the
  // way real renders do — a scalar brightness match can't line this up with
  // the reference, a histogram LUT can. convertTo (not clone — SHALLOW in this
  // build) gives an independent buffer to write the curve into.
  const mkDark = () => {
    const d = new cv.Mat();
    base.convertTo(d, cv.CV_8UC3);
    const data = d.data;
    for (let p = 0; p < data.length; p++)
      data[p] = Math.round(255 * Math.pow(data[p] / 255, 1.15) * 0.6);
    return d;
  };
  // A saturated "subject" present only in the dark frame — well-exposed and
  // colourful there, so Mertens fusion weights it strongly and would carry it
  // straight into the result as a ghost.
  const darkClean = mkDark();
  const darkGhost = mkDark();
  const square = { x: 44, y: 40, width: 32, height: 32 };
  const roi = darkGhost.roi(new cv.Rect(square.x, square.y, square.width, square.height));
  roi.setTo(new cv.Scalar(200, 70, 50));
  roi.delete();

  // With 2 frames the reference is frames[1] — the clean bright exposure.
  const fuse = (dark: Mat, deghost: "off" | "high") =>
    hdrMerge(cv, [dark, base], { align: false, method: "fusion", tonemap: "reinhard", deghost });
  const baseline = await fuse(darkClean, "off"); // no ghost anywhere
  const ghosted = await fuse(darkGhost, "off");
  const deghosted = await fuse(darkGhost, "high");

  const ghostErr = regionMeanDiff(ghosted, baseline, square);
  const cleanErr = regionMeanDiff(deghosted, baseline, square);
  assert.ok(ghostErr > 10, `without deghost the subject leaks through (diff ${ghostErr.toFixed(1)})`);
  assert.ok(cleanErr < ghostErr / 2, `deghost removes most of it (${cleanErr.toFixed(1)} vs ${ghostErr.toFixed(1)})`);
  // Away from the motion, deghosting must not disturb the image.
  const still = regionMeanDiff(deghosted, ghosted, { x: 100, y: 70, width: 40, height: 40 });
  assert.ok(still < 2, `static regions untouched (diff ${still.toFixed(2)})`);

  base.delete(); darkClean.delete(); darkGhost.delete();
  baseline.delete(); ghosted.delete(); deghosted.delete();
});

test("focus stack chains alignment through progressive shifts (3 frames)", async () => {
  // Shifts accumulate across the ramp — each frame registers to its neighbour
  // and the composed homographies bring both ends onto the middle reference.
  const base = richBase(200, 150);
  const f0 = shift(base, 8, 5);
  const f1 = base.clone();
  const f2 = shift(base, -7, 4);
  base.delete();

  const result = await focusStack(cv, providerOf([f0, f1, f2]), 3, {
    align: true,
    method: "detail",
    contrastRadius: 15,
  });
  const res8 = new cv.Mat();
  result.convertTo(res8, cv.CV_8UC3);
  assert.equal(res8.cols, 200);
  assert.equal(res8.rows, 150);
  const c = res8.roi(new cv.Rect(30, 30, 140, 90));
  assert.ok(sharpness(c) > 100, `misregistration would blur the centre (${sharpness(c).toFixed(0)})`);
  c.delete(); res8.delete(); result.delete();
});

test("HDR alignment chains adjacent exposures across a shifted 3-frame bracket", async () => {
  // Shifts accumulate down the exposure ladder; the truth is the same bracket
  // with no camera movement at all. Aligned output should approach it, the
  // unaligned merge should not.
  const base = richBase(160, 120);
  const dim = (src: Mat, gain: number) => {
    const d = new cv.Mat();
    src.convertTo(d, cv.CV_8UC3, gain);
    return d;
  };
  // The middle frame is the alignment reference plane — keep it still and
  // shift both ends, as a handheld bracket does around its middle exposure.
  const bright = base.clone();
  const midStill = dim(base, 0.7);
  const darkStill = dim(base, 0.45);
  const brightShift = shift(base, -6, 3);
  const darkShift = shift(base, 8, 5);
  darkShift.convertTo(darkShift, cv.CV_8UC3, 0.45);
  base.delete();

  const opts = { method: "fusion" as const, tonemap: "reinhard" as const };
  const truth = await hdrMerge(cv, [darkStill, midStill, bright], { align: false, ...opts });
  const misaligned = await hdrMerge(cv, [darkShift, midStill, brightShift], { align: false, ...opts });
  const aligned = await hdrMerge(cv, [darkShift, midStill, brightShift], { align: true, ...opts });

  const centre = { x: 25, y: 25, width: 110, height: 70 };
  const misErr = regionMeanDiff(misaligned, truth, centre);
  const alnErr = regionMeanDiff(aligned, truth, centre);
  assert.ok(misErr > 8, `shifted frames visibly smear the merge (diff ${misErr.toFixed(1)})`);
  assert.ok(alnErr < misErr / 2, `chained alignment recovers the still merge (${alnErr.toFixed(1)} vs ${misErr.toFixed(1)})`);
  bright.delete(); midStill.delete(); darkStill.delete(); brightShift.delete(); darkShift.delete();
  truth.delete(); misaligned.delete(); aligned.delete();
});

test("HDR fusion with auto-align (equalized-grey homography path)", async () => {
  // Different exposure + a shift: alignment equalizes greys so ORB matches across
  // the brightness change, then fuses.
  const base = richBase(160, 120);
  const bright = base.clone();
  const darkShifted = shift(base, 5, 3);
  darkShifted.convertTo(darkShifted, cv.CV_8UC3, 0.5); // simulate a darker exposure
  base.delete();

  const out = await hdrMerge(cv, [bright, darkShifted], { align: true, method: "fusion", tonemap: "reinhard" });
  assert.equal(out.channels(), 3);
  assert.equal(out.cols, 160);
  const { maxVal } = cv.minMaxLoc(reduceMax(out));
  assert.ok(isFinite(maxVal) && maxVal > 1, `aligned HDR produced a real image (max ${maxVal.toFixed(1)})`);
  bright.delete(); darkShifted.delete(); out.delete();
});
