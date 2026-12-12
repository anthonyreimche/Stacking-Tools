// Cylindrical panorama pipeline — the full shape real stitchers use:
//
//   1. GEOMETRY   Per-frame camera ROTATIONS + shared focal, refined by bundle
//                 adjustment over the pairwise ORB matches (pano-rot.ts) — the
//                 model a panning camera actually obeys. Wave correction levels
//                 the row. Frames project through their rotation onto a shared
//                 cylinder; no chained 2D transforms, so no accumulated drift
//                 and no sky/ground divergence.
//   2. PHOTOMETRY Global exposure compensation (always on, overlap-measured
//                 with EXIF fallback) seeds a parametric model fitted to the
//                 overlaps (photometry.ts): per-frame luma response, shared
//                 lens falloff in source coordinates, bounded channel gains —
//                 colour-safe by construction.
//   3. SEAMS      A graph-cut seam through each overlap where the corrected
//                 frames agree best. Each pixel then comes from exactly one
//                 frame; residual parallax stops ghosting because there is no
//                 cross-fade to double it.
//   4. BLEND      Multiband along the feathered seam masks, processed in
//                 memory-bounded canvas STRIPS: per strip, each frame's needed
//                 source rows are crop-decoded (browser-side), rotation-warped,
//                 corrected and folded — so canvas size is disk-bound, not
//                 heap-bound.
//
// Everything is DOM-free; the Node suite drives it with Mat-backed sources
// against synthetic ground truth (known focal, roll, vignette, exposure).

import type { CV, Mat } from "./cv.ts";
import { freeAll, deepClone } from "./mem.ts";
import {
  toGray,
  normalizeForFeatures,
  detectFeatures,
  matchFeatures,
  freeFeatures,
} from "./align.ts";
import {
  collectSamples,
  fitPhotometry,
  holdHighlights,
  fitChannelGains,
  frameCorrections,
  correctPixels,
  type LumaCurve,
  type Vignette,
} from "./photometry.ts";
import { samplesOf, to255Scale } from "./depth.ts";
import {
  buildLaplacian,
  buildGaussian,
  collapse,
  freePyramid,
} from "./pyramid.ts";
import { tick, clamp, EXPOSURE_GAMMA } from "./util.ts";
import { cutOverlap } from "./graphcut.ts";
import { say } from "./messages.ts";
import {
  bundleAdjust,
  centerYaw,
  expSO3,
  m3Mul,
  m3T,
  m3V,
  rotationFromHomography,
  waveCorrect,
  sweepAcross,
  yawOf,
  distortNorm,
  undistortNorm,
  lensFoldRadius,
  type BAPair,
  type Mat3,
  type Vec3,
} from "./pano-rot.ts";

// ── Focal estimation ─────────────────────────────────────────────────────────

/** 3×3 row-major multiply. */
function mul3(a: number[], b: number[]): number[] {
  const o = new Array(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}

/** Re-express a pixel-coordinate homography (B px → A px) in coordinates
 *  centred on each image's principal point. */
export function centerHomography(
  h: number[],
  aW: number,
  aH: number,
  bW: number,
  bH: number,
): number[] {
  const toCenterA = [1, 0, -aW / 2, 0, 1, -aH / 2, 0, 0, 1];
  const fromCenterB = [1, 0, bW / 2, 0, 1, bH / 2, 0, 0, 1];
  return mul3(toCenterA, mul3(h, fromCenterB));
}

/** Szeliski's closed-form focal estimates from one centred homography
 *  (OpenCV stitching autocalib, focalsFromHomography). Either estimate may be
 *  absent when the homography doesn't constrain it. */
export function focalsFromHomography(hIn: number[]): { f0?: number; f1?: number } {
  const h = hIn.map((v) => v / hIn[8]);
  const out: { f0?: number; f1?: number } = {};

  let d1 = h[6] * h[7];
  let d2 = (h[7] - h[6]) * (h[7] + h[6]);
  let v1 = -(h[0] * h[1] + h[3] * h[4]) / d1;
  let v2 = (h[0] * h[0] + h[3] * h[3] - h[1] * h[1] - h[4] * h[4]) / d2;
  if (v1 < v2) [v1, v2] = [v2, v1];
  if (v1 > 0 && v2 > 0) out.f1 = Math.sqrt(Math.abs(d1) > Math.abs(d2) ? v1 : v2);
  else if (v1 > 0) out.f1 = Math.sqrt(v1);

  d1 = h[0] * h[3] + h[1] * h[4];
  d2 = h[0] * h[0] + h[1] * h[1] - h[3] * h[3] - h[4] * h[4];
  v1 = -h[2] * h[5] / d1;
  v2 = (h[5] * h[5] - h[2] * h[2]) / d2;
  if (v1 < v2) [v1, v2] = [v2, v1];
  if (v1 > 0 && v2 > 0) out.f0 = Math.sqrt(Math.abs(d1) > Math.abs(d2) ? v1 : v2);
  else if (v1 > 0) out.f0 = Math.sqrt(v1);

  return out;
}

/** Median focal across pairwise estimates, in the same pixel units as the
 *  homographies. Returns 0 when nothing usable was found. */
export function estimateFocalFromHomographies(centeredHoms: number[][]): number {
  const est: number[] = [];
  for (const h of centeredHoms) {
    const { f0, f1 } = focalsFromHomography(h);
    if (f0 && f1 && isFinite(f0) && isFinite(f1)) est.push(Math.sqrt(f0 * f1));
    else if (f0 && isFinite(f0)) est.push(f0);
    else if (f1 && isFinite(f1)) est.push(f1);
  }
  if (!est.length) return 0;
  est.sort((a, b) => a - b);
  return est[est.length >> 1];
}

// ── Cylinder warp maps ───────────────────────────────────────────────────────

/** Unwrapped size of a w×h frame on a cylinder of focal f. Width shrinks
 *  (u = f·atan(x/f)); height is preserved at the centre column. */
export function cylinderSize(w: number, h: number, f: number): { w: number; h: number } {
  return { w: Math.round(2 * f * Math.atan(w / 2 / f)), h };
}

/** Remap maps (CV_32F x/y) for cylinder rows [rowStart, rowStart+rowCount).
 *  dst(u,v) samples src(x,y):  x = f·tan(u/f),  y = v·sqrt(x²+f²)/f
 *  with u,v centred on the unwrapped image and x,y on the source. `srcRowOff`
 *  shifts the y map when the caller feeds a cropped source (crop-decode). */
export function cylinderMaps(
  cv: CV,
  srcW: number,
  srcH: number,
  f: number,
  rowStart: number,
  rowCount: number,
  srcRowOff = 0,
): { mapX: Mat; mapY: Mat; outW: number } {
  const { w: outW, h: outH } = cylinderSize(srcW, srcH, f);
  const mapX = new cv.Mat(rowCount, outW, cv.CV_32FC1);
  const mapY = new cv.Mat(rowCount, outW, cv.CV_32FC1);
  const mx = mapX.data32F;
  const my = mapY.data32F;
  const cu = outW / 2;
  const cv2 = outH / 2;
  const cx = srcW / 2;
  const cy = srcH / 2;
  for (let r = 0; r < rowCount; r++) {
    const v = rowStart + r - cv2;
    for (let c = 0; c < outW; c++) {
      const theta = (c - cu) / f;
      const x = f * Math.tan(theta);
      const y = (v * Math.sqrt(x * x + f * f)) / f;
      const idx = r * outW + c;
      mx[idx] = x + cx;
      my[idx] = y + cy - srcRowOff;
    }
  }
  return { mapX, mapY, outW };
}

/** Maps to synthesize a PLANAR frame from an unwrapped cylinder texture
 *  (test helper — the exact inverse relationship of cylinderMaps). */
export function planarFromCylinderMaps(
  cv: CV,
  frameW: number,
  frameH: number,
  f: number,
  texW: number,
  texH: number,
  uOffset: number,
): { mapX: Mat; mapY: Mat } {
  const mapX = new cv.Mat(frameH, frameW, cv.CV_32FC1);
  const mapY = new cv.Mat(frameH, frameW, cv.CV_32FC1);
  const mx = mapX.data32F;
  const my = mapY.data32F;
  for (let r = 0; r < frameH; r++) {
    const y = r - frameH / 2;
    for (let c = 0; c < frameW; c++) {
      const x = c - frameW / 2;
      const d = Math.sqrt(x * x + f * f);
      const idx = r * frameW + c;
      mx[idx] = f * Math.atan(x / f) + uOffset + texW / 2;
      my[idx] = (f * y) / d + texH / 2;
    }
  }
  return { mapX, mapY };
}

// ── Pairwise registration (matched points for bundle adjustment) ─────────────

export interface MatchedPair {
  /** Inlier point pairs, RAW pixel coords of each frame (a = first, b = second). */
  pts: { ax: number; ay: number; bx: number; by: number }[];
  /** RANSAC homography mapping b px → a px (raw coords), when one fit. */
  H?: Mat3;
  inliers: number;
}

/** ORB-match two greys and keep the RANSAC-consistent pairs. The homography is
 *  only a robust FILTER (and a focal/rotation seed) — the geometry itself is
 *  bundle-adjusted from the point pairs. */
export function matchPairs(
  cv: CV,
  aGray: Mat,
  bGray: Mat,
  nfeatures: number,
): MatchedPair | null {
  const fa = detectFeatures(cv, aGray, nfeatures);
  const fb = detectFeatures(cv, bGray, nfeatures);
  try {
    const matches = matchFeatures(cv, fb.desc, fa.desc, 0.75);
    if (matches.length < 12) return null;
    const all = matches.map((m) => {
      const a = fa.kp.get(m.ti).pt;
      const b = fb.kp.get(m.qi).pt;
      return { ax: a.x, ay: a.y, bx: b.x, by: b.y };
    });

    const src = new cv.Mat(all.length, 1, cv.CV_32FC2);
    const dst = new cv.Mat(all.length, 1, cv.CV_32FC2);
    for (let i = 0; i < all.length; i++) {
      src.data32F[i * 2] = all[i].bx;
      src.data32F[i * 2 + 1] = all[i].by;
      dst.data32F[i * 2] = all[i].ax;
      dst.data32F[i * 2 + 1] = all[i].ay;
    }
    const mask = new cv.Mat();
    // Threshold 4 px: wide-angle distortion bends a true rotation's matches.
    const M = cv.findHomography(src, dst, cv.RANSAC, 4, mask);
    let out: MatchedPair | null = null;
    if (M && !M.empty()) {
      const pts: MatchedPair["pts"] = [];
      for (let i = 0; i < mask.rows; i++) if (mask.data[i]) pts.push(all[i]);
      if (pts.length >= 12)
        out = { pts, H: Array.from(M.data64F) as Mat3, inliers: pts.length };
    }
    freeAll(M, mask, src, dst);
    // Degenerate homography: hand ALL ratio-test matches to the Huber-robust
    // bundle adjustment rather than failing the pair outright.
    if (!out) out = { pts: all, inliers: all.length };
    return out;
  } finally {
    freeFeatures(fa);
    freeFeatures(fb);
  }
}

// ── Strip planning ───────────────────────────────────────────────────────────

/** Peak fold memory per strip pixel: num/den pyramids + one frame's transient
 *  lap/weight pyramids + the composite, plus every frame's corrected band
 *  (float, over its own span — a row's frames overlap ~1.4× the canvas). */
export const STRIP_BYTES_PER_PX = 128;
const STRIP_LEVELS_MAX = 6;
const STRIP_LEVELS_MIN = 3;

export interface Strip {
  y: number;
  h: number;
}

export interface StripPlan {
  strips: Strip[];
  /** Blend pyramid depth — adaptive: very wide canvases trade blend radius for
   *  thinner strips that still fit the heap. */
  levels: number;
  margin: number;
}

/** Split canvasH rows into strips whose fold memory fits the budget, choosing
 *  the deepest pyramid the width allows. Null when even a sliver can't fit. */
export function planStrips(
  canvasW: number,
  canvasH: number,
  budgetBytes: number,
): StripPlan | null {
  const usable = budgetBytes * 0.6;
  for (let levels = STRIP_LEVELS_MAX; levels >= STRIP_LEVELS_MIN; levels--) {
    const margin = 1 << levels;
    const minPadded = 3 * margin;
    if (canvasW * minPadded * STRIP_BYTES_PER_PX > usable) continue;
    const maxRows = Math.floor(usable / (canvasW * STRIP_BYTES_PER_PX)) - 2 * margin;
    const rows = clamp(maxRows, margin, canvasH);
    const strips: Strip[] = [];
    for (let y = 0; y < canvasH; y += rows) strips.push({ y, h: Math.min(rows, canvasH - y) });
    return { strips, levels, margin };
  }
  return null;
}

// ── Photometry: global exposure compensation ─────────────────────────────────
// An auto-exposure sweep steps whole stops between frames — far beyond what the
// residual gain maps (clamped near 1) can or should absorb. Compensating it is
// basic correctness, so it is ALWAYS on: every real stitcher (Lightroom
// included) equalizes exposure before any spatial correction.

/** Per-frame gamma-space exposure multipliers that equalize the row. Each
 *  adjacent overlap votes with its median luma ratio — data-driven, so it
 *  catches exposure steps whatever their cause (AE sweep, per-photo develop
 *  edits). A pair with no usable overlap falls back to the frames' EXIF
 *  exposure ratio. Multipliers chain across the row, anchor at the median
 *  frame (the mosaic keeps a representative brightness) and clamp at ~±4.5
 *  stops. Runs on the low-res canvas warps. */
export function estimateExposureGamma(
  cv: CV,
  lowWarps: Mat[],
  lowCovs: Mat[],
  exifExposure: (number | null)[],
): number[] {
  const n = lowWarps.length;
  const w = lowCovs[0].cols;
  const h = lowCovs[0].rows;
  const lumas = lowWarps.map((m) => {
    const g = new cv.Mat();
    cv.cvtColor(m, g, cv.COLOR_RGB2GRAY);
    const d = new Uint8Array(g.data); // copy — heap growth detaches live views
    g.delete();
    return d;
  });
  const covs = lowCovs.map((c) => new Uint8Array(c.data));

  const mult: number[] = [1];
  for (let i = 0; i < n - 1; i++) {
    const ratios: number[] = [];
    for (let p = 0; p < w * h; p++) {
      if (covs[i][p] <= 128 || covs[i + 1][p] <= 128) continue;
      const a = lumas[i][p];
      const b = lumas[i + 1][p];
      // Clipped or near-empty pixels lie about the ratio.
      if (a < 8 || a > 247 || b < 8 || b > 247) continue;
      ratios.push(a / b);
    }
    let m: number;
    if (ratios.length >= 64) {
      ratios.sort((x, y) => x - y);
      m = ratios[ratios.length >> 1];
    } else if (exifExposure[i] && exifExposure[i + 1]) {
      m = Math.pow(exifExposure[i]! / exifExposure[i + 1]!, 1 / EXPOSURE_GAMMA);
    } else {
      m = 1;
    }
    mult.push(mult[i] * m); // bring frame i+1 to frame i's corrected level
  }

  const sorted = [...mult].sort((a, b) => a - b);
  const anchor = sorted[sorted.length >> 1] || 1;
  return mult.map((m) => clamp(m / anchor, 0.22, 4.5));
}

// ── Seams: graph-cut ownership through each overlap ─────────────────────────

/** In-place separable max filter (radius r) — grows disagreement regions so
 *  motion footprints merge before the cut. */
function dilateMax(a: Float32Array, w: number, h: number, r: number): void {
  const tmp = new Float32Array(a.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let d = -r; d <= r; d++) {
        const xx = x + d;
        if (xx >= 0 && xx < w) m = Math.max(m, a[y * w + xx]);
      }
      tmp[y * w + x] = m;
    }
  for (let x = 0; x < w; x++)
    for (let y = 0; y < h; y++) {
      let m = 0;
      for (let d = -r; d <= r; d++) {
        const yy = y + d;
        if (yy >= 0 && yy < h) m = Math.max(m, tmp[yy * w + x]);
      }
      a[y * w + x] = m;
    }
}

/** Low-pass (low-res px) under which the seam compares frames: wider than
 *  the texture shift between hand-held shots, narrower than a person. */
const DISAGREEMENT_SIGMA = 2;

/** Ownership masks via GRAPH-CUT seams (see graphcut.ts): each canvas pixel
 *  belongs to one frame, with the boundary free to take any shape — it routes
 *  around moving subjects and hides along gradients instead of slicing a
 *  near-vertical line through smooth sky the way a DP column seam must.
 *  Frames are folded left to right against the running mosaic composite.
 *  Returns feathered 32FC1 masks (0..1, per-pixel partition of unity). */
export function seamMasks(
  cv: CV,
  lowWarps: Mat[], // gain-corrected 8UC3 low warps
  lowCovs: Mat[], // 8UC1
): Mat[] {
  const n = lowWarps.length;
  const w = lowCovs[0].cols;
  const h = lowCovs[0].rows;
  const owner = new Int16Array(w * h).fill(-1);

  // Disagreement is read on a low-passed grey. Hand-held frames shift close
  // texture (foliage, railings) by a pixel or two between shots; compared
  // sharp, that reads as disagreement everywhere and the cut loses sight of
  // what actually moved, slicing hikers in half. Low-passed, misregistered
  // texture agrees and a moved subject still stands out.
  const grayData: Uint8Array[] = [];
  const softData: Uint8Array[] = [];
  for (const m of lowWarps) {
    const g = new cv.Mat();
    cv.cvtColor(m, g, cv.COLOR_RGB2GRAY);
    grayData.push(new Uint8Array(g.data)); // copy — heap growth detaches live views
    cv.GaussianBlur(g, g, new cv.Size(0, 0), DISAGREEMENT_SIGMA);
    softData.push(new Uint8Array(g.data));
    g.delete();
  }
  // Copied AFTER the allocations above for the same reason.
  const covData = lowCovs.map((c) => new Uint8Array(c.data));

  // |∇| of a grey grid (central differences) — the cut-masking texture signal.
  const gradOf = (g: Uint8Array): Float32Array => {
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        const dx = Math.abs(g[y * w + Math.min(w - 1, x + 1)] - g[y * w + Math.max(0, x - 1)]);
        const dy = Math.abs(g[Math.min(h - 1, y + 1) * w + x] - g[Math.max(0, y - 1) * w + x]);
        out[p] = dx + dy;
      }
    return out;
  };
  const grads = grayData.map(gradOf);

  // Running mosaic composite: grey + gradient of whatever currently owns each px.
  const mosaicGray = new Uint8Array(w * h);
  const mosaicGrad = new Float32Array(w * h);

  for (let i = 0; i < n; i++) {
    if (i === 0) {
      for (let p = 0; p < w * h; p++)
        if (covData[0][p] > 128) {
          owner[p] = 0;
          mosaicGray[p] = softData[0][p];
          mosaicGrad[p] = grads[0][p];
        }
      continue;
    }
    // Contested = this frame's coverage ∩ mosaic-so-far; bbox for the cut.
    let x0 = w;
    let x1 = -1;
    let y0 = h;
    let y1 = -1;
    let any = false;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        if (covData[i][p] > 128 && owner[p] >= 0) {
          any = true;
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    if (!any) {
      for (let p = 0; p < w * h; p++)
        if (covData[i][p] > 128 && owner[p] === -1) {
          owner[p] = i;
          mosaicGray[p] = softData[i][p];
          mosaicGrad[p] = grads[i][p];
        }
      continue;
    }
    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    const contested = new Uint8Array(bw * bh);
    const sSeed = new Uint8Array(bw * bh);
    const tSeed = new Uint8Array(bw * bh);
    const diff = new Float32Array(bw * bh);
    const grad = new Float32Array(bw * bh);
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) {
        const p = (y0 + y) * w + (x0 + x);
        const b = y * bw + x;
        const inNew = covData[i][p] > 128;
        const inMosaic = owner[p] >= 0;
        if (!(inNew && inMosaic)) continue;
        contested[b] = 1;
        diff[b] = Math.abs(mosaicGray[p] - softData[i][p]);
        grad[b] = 0.5 * (mosaicGrad[p] + grads[i][p]);
        // Hard seeds: contested pixels touching territory only one side holds.
        for (const [nx, ny] of [
          [x0 + x - 1, y0 + y],
          [x0 + x + 1, y0 + y],
          [x0 + x, y0 + y - 1],
          [x0 + x, y0 + y + 1],
        ] as const) {
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          const qNew = covData[i][q] > 128;
          const qMosaic = owner[q] >= 0;
          if (qMosaic && !qNew) sSeed[b] = 1;
          if (qNew && !qMosaic) tSeed[b] = 1;
        }
      }
    // Dilate the disagreement so the two positions of a MOVED subject merge
    // into one region — otherwise the cut slips through the agreeing corridor
    // between them and the mosaic keeps BOTH copies.
    dilateMax(diff, bw, bh, 6);
    const labels = cutOverlap({ w: bw, h: bh, contested, sSeed, tSeed, diff, grad });
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) {
        const p = (y0 + y) * w + (x0 + x);
        if (labels[y * bw + x]) {
          owner[p] = i;
          mosaicGray[p] = softData[i][p];
          mosaicGrad[p] = grads[i][p];
        }
      }
    // New-only territory joins the mosaic as-is.
    for (let p = 0; p < w * h; p++)
      if (covData[i][p] > 128 && owner[p] === -1) {
        owner[p] = i;
        mosaicGray[p] = softData[i][p];
        mosaicGrad[p] = grads[i][p];
      }
  }

  // Masks + feather + renormalize. The blur softens the seam a few low-res px
  // (tens of full-res px) so the multiband blend has a gradient to work with;
  // renormalizing to a per-pixel sum of 1 keeps the feathered ownership an
  // exact partition — any weight gap gets amplified by the blend's
  // normalization into washed-out bands. Returned as 32FC1 in 0..1.
  const masks: Mat[] = [];
  const sum = new cv.Mat(h, w, cv.CV_32FC1, new cv.Scalar(1e-4));
  for (let i = 0; i < n; i++) {
    const m = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
    const md = m.data;
    for (let p = 0; p < w * h; p++) if (owner[p] === i) md[p] = 255;
    const soft = new cv.Mat();
    cv.GaussianBlur(m, soft, new cv.Size(5, 5), 0);
    m.delete();
    const f = new cv.Mat();
    soft.convertTo(f, cv.CV_32FC1, 1 / 255);
    soft.delete();
    masks.push(f);
  }
  confineToCoverage(cv, masks, lowCovs, sum);
  sum.delete();
  return masks;
}

/** Zero each frame's weight wherever the frame has no content, then
 *  renormalize the set to a per-pixel partition. A feather or blur that
 *  reaches past a frame's coverage edge would otherwise hand weight to its
 *  no-content filler — a darkening fringe (up to the blur radius wide) along
 *  every seam that runs near a frame edge. `sum` is a caller-owned 32FC1
 *  scratch mat pre-filled with a small epsilon. */
function confineToCoverage(cv: CV, masks: Mat[], covs: Mat[], sum: Mat): void {
  for (let i = 0; i < masks.length; i++) {
    const inside = new cv.Mat();
    cv.threshold(covs[i], inside, 128, 1, cv.THRESH_BINARY);
    const inside32 = new cv.Mat();
    inside.convertTo(inside32, cv.CV_32FC1);
    cv.multiply(masks[i], inside32, masks[i]);
    cv.add(sum, masks[i], sum);
    freeAll(inside, inside32);
  }
  for (const m of masks) cv.divide(m, sum, m);
}

// ── The stitcher ─────────────────────────────────────────────────────────────

export interface CylFrameSource {
  /** Working-resolution frame size (pre-warp). */
  width: number;
  height: number;
  /** EXIF 35mm-equivalent focal length, when known. */
  focal35?: number;
  /** Linear exposure from EXIF (t·ISO/N², see exposureFromExif) — the fallback
   *  exposure-compensation vote when a pair's overlap can't be measured. */
  exposure?: number;
  /** Decode source rows [sy, sy+sh) at working resolution, as a 16UC3 (or
   *  8UC3) Mat — the pixels the strips blend. */
  decodeRows(sy: number, sh: number): Promise<Mat>;
  /** Decode a small (long edge ≈ smallEdge) full frame for matching, as an
   *  8UC3 proxy: matching, the photometric fit and the seams read it, and
   *  their geometry, corrections and masks are applied to the decodeRows
   *  pixels. */
  decodeSmall(smallEdge: number): Promise<Mat>;
}

export interface CylOptions {
  nfeatures: number;
  straighten: boolean;
  /** Seam-based deghosting: one source frame per pixel. Off = smooth blend. */
  seams: boolean;
  memoryBudget: number;
  /** Emit one finished canvas strip (16-bit RGB rows, top to bottom). */
  emitStrip(y: number, h: number, w: number, rgb16: Uint16Array): void;
  onProgress?: (frac: number, msg: string) => void;
  /** Intermediate results (camera solve, photometric model, overlap
   *  mismatch) for diagnostics harnesses. */
  onDebug?: <S extends keyof CylDebug>(stage: S, info: CylDebug[S]) => void;
}

export interface CylDebug {
  geometry: {
    inliers: number[];
    focalSmall: number;
    focalInit: number;
    k1: number;
    k2: number;
    rmse: number;
  };
  photometry: {
    samples: number;
    exposureInit: number[];
    curves: LumaCurve[];
    vignette: Vignette;
    gains: number[][];
    mismatchBefore: number[][];
    mismatchAfter: number[][];
    lowWidth: number;
    lowHeight: number;
    lowWarps: Uint8Array[];
    lowCoverage: Uint8Array[];
  };
}

/** Mean |Δ| between adjacent low-res warps where both cover, split into the
 *  top and bottom halves of the canvas (sky vs ground on a typical row). */
function overlapMismatch(pixels: Uint8Array[], coverage: Uint8Array[], w: number, h: number): number[][] {
  const out: number[][] = [];
  for (let i = 0; i + 1 < pixels.length; i++) {
    const sums = [0, 0];
    const counts = [0, 0];
    for (let p = 0; p < w * h; p++) {
      if (coverage[i][p] <= 128 || coverage[i + 1][p] <= 128) continue;
      const half = p / w < h / 2 ? 0 : 1;
      for (let ch = 0; ch < 3; ch++) sums[half] += Math.abs(pixels[i][p * 3 + ch] - pixels[i + 1][p * 3 + ch]);
      counts[half] += 3;
    }
    out.push(sums.map((s, k) => s / Math.max(1, counts[k])));
  }
  return out;
}

const SMALL_EDGE = 1200;

/** Grey-level spread between overlapping frames (8-bit) at which they count
 *  as agreeing, and at which they count as showing different things. */
const AGREE_SPREAD = 8;
const DISAGREE_SPREAD = 24;

/** Widen ownership masks into a smooth partition: heavy blur, confined to each
 *  frame's coverage, then per-pixel renormalization back to a sum of 1 (a
 *  blur alone opens weight gaps that the blend normalization amplifies into
 *  bands).
 *
 *  The wide cross-fade is for tone, and only where the frames show the same
 *  thing. Where they disagree (a cloud that drifted, a branch that swayed)
 *  it would mix one frame's subject with another's background into a
 *  translucent ghost, so there the masks keep the seam's ownership. */
export function blurRenormMasks(cv: CV, masks: Mat[], covs: Mat[], lowWarps: Mat[]): Mat[] {
  const rows = masks[0].rows;
  const cols = masks[0].cols;
  const k = Math.max(9, (Math.round(Math.min(rows, cols) / 4) * 2 + 1));
  const out = masks.map((m) => {
    const b = new cv.Mat();
    cv.GaussianBlur(m, b, new cv.Size(k, k), 0);
    return b;
  });

  const gate = disagreementGate(cv, lowWarps, covs);
  for (let i = 0; i < out.length; i++) {
    const wide = out[i].data32F;
    const own = masks[i].data32F;
    for (let p = 0; p < gate.length; p++) wide[p] += gate[p] * (own[p] - wide[p]);
  }

  const sum = new cv.Mat(rows, cols, cv.CV_32FC1, new cv.Scalar(1e-4));
  confineToCoverage(cv, out, covs, sum);
  sum.delete();
  return out;
}

/** Per low-res pixel, 0 where the frames covering it agree and 1 where they
 *  show different things, grown a little past the disagreement and softened
 *  so the switch between cross-fade and ownership never shows as an edge. */
function disagreementGate(cv: CV, lowWarps: Mat[], covs: Mat[]): Float32Array {
  const rows = covs[0].rows;
  const cols = covs[0].cols;
  const greys = lowWarps.map((m) => {
    const g = new cv.Mat();
    cv.cvtColor(m, g, cv.COLOR_RGB2GRAY);
    cv.GaussianBlur(g, g, new cv.Size(3, 3), 0);
    const d = new Uint8Array(g.data); // copy — heap growth detaches live views
    g.delete();
    return d;
  });
  const covData = covs.map((c) => new Uint8Array(c.data));
  const gate = new Float32Array(rows * cols);
  for (let p = 0; p < gate.length; p++) {
    let lo = 255;
    let hi = 0;
    for (let i = 0; i < greys.length; i++) {
      if (covData[i][p] <= 128) continue;
      lo = Math.min(lo, greys[i][p]);
      hi = Math.max(hi, greys[i][p]);
    }
    gate[p] = clamp((hi - lo - AGREE_SPREAD) / (DISAGREE_SPREAD - AGREE_SPREAD), 0, 1);
  }
  dilateMax(gate, cols, rows, 3);
  const m = cv.matFromArray(rows, cols, cv.CV_32FC1, gate);
  cv.GaussianBlur(m, m, new cv.Size(5, 5), 0);
  const soft = Float32Array.from(m.data32F);
  m.delete();
  // The blur pulls a dilated disagreement's core below 1; keep it whole.
  for (let p = 0; p < soft.length; p++) if (gate[p] >= 1) soft[p] = 1;
  return soft;
}

/** Feather weight fallback (seams off): distance transform of the coverage. */
function coverageWeight(cv: CV, cov: Mat): Mat {
  const bin = new cv.Mat();
  cv.threshold(cov, bin, 128, 255, cv.THRESH_BINARY);
  const weight = new cv.Mat();
  cv.distanceTransform(bin, weight, cv.DIST_L2, 3);
  bin.delete();
  return weight;
}

/** Stitch a single row of frames on a cylinder, streaming blended strips.
 *  Returns the canvas size; pixels leave through opts.emitStrip. */
export async function stitchCylindrical(
  cv: CV,
  sources: CylFrameSource[],
  opts: CylOptions,
): Promise<{ canvasW: number; canvasH: number; quarterTurn: boolean }> {
  const n = sources.length;
  if (n < 2) throw new Error(say("Panorama stitching needs at least 2 photos."));
  const progress = opts.onProgress ?? (() => {});

  // ── 1. Smalls, matches, bundle adjustment ──────────────────────────────────
  progress(0.16, say("Matching frames…"));
  const smalls: Mat[] = [];
  for (const s of sources) smalls.push(await s.decodeSmall(SMALL_EDGE));
  const smallScale = smalls[0].cols / sources[0].width;

  // Local-contrast normalized greys: an auto-exposure sweep otherwise starves
  // the darker frames of corners and the alignment drifts on the few left.
  const grays = smalls.map((s) => {
    const gray = toGray(cv, s);
    const norm = normalizeForFeatures(cv, gray);
    gray.delete();
    return norm;
  });
  const adjacent: MatchedPair[] = [];
  try {
    for (let i = 0; i < n - 1; i++) {
      const mp = matchPairs(cv, grays[i], grays[i + 1], opts.nfeatures);
      if (!mp || mp.inliers < 12)
        throw new Error(
          say(
            "Couldn't find enough overlap between image {first} and {second}. Ensure the photos overlap by ~30% and are a single left-to-right row. Raising Feature matching may help low-texture scenes.",
            { first: i + 1, second: i + 2 },
          ),
        );
      adjacent.push(mp);
      progress(0.16 + 0.06 * ((i + 1) / (n - 1)), say("Matching {done}/{total}", { done: i + 1, total: n - 1 }));
      await tick();
    }
  } finally {
    if (adjacent.length < n - 1) freeAll(...grays);
  }
  // Skip-one pairs add rigidity where three frames share ground (optional).
  const extras: { i: number; j: number; mp: MatchedPair }[] = [];
  for (let i = 0; i + 2 < n; i++) {
    const mp = matchPairs(cv, grays[i], grays[i + 2], opts.nfeatures);
    if (mp && mp.H && mp.inliers >= 30) extras.push({ i, j: i + 2, mp });
    await tick();
  }
  freeAll(...grays);

  // Focal init (small px): EXIF median, else Szeliski autocalib from the pair
  // homographies, else a ~58° horizontal FOV guess. A 35 mm equivalent is
  // against the frame's long side (36 mm), whichever way it was held.
  let fSmall = 0;
  const exifF = sources
    .map((s, i) => (s.focal35 && s.focal35 > 0 ? (s.focal35 / 36) * Math.max(smalls[i].cols, smalls[i].rows) : 0))
    .filter((v) => v > 0);
  if (exifF.length) {
    exifF.sort((a, b) => a - b);
    fSmall = exifF[exifF.length >> 1];
  }
  const centeredHs = adjacent.map((mp, i) =>
    mp.H
      ? centerHomography(mp.H, smalls[i].cols, smalls[i].rows, smalls[i + 1].cols, smalls[i + 1].rows)
      : null,
  );
  if (!fSmall) {
    const est = estimateFocalFromHomographies(centeredHs.filter((h): h is number[] => !!h));
    if (est > 0) fSmall = est;
  }
  if (!fSmall) fSmall = 0.9 * smalls[0].cols;

  // Init rotations by chaining per-pair relative rotations, then refine ALL of
  // them (plus the focal) against the raw matches.
  const rInit: Mat3[] = [expSO3([0, 0, 0])]; // frame 0 = identity
  for (let i = 0; i < n - 1; i++) {
    let rel: Mat3;
    const Hc = centeredHs[i];
    if (Hc) {
      rel = rotationFromHomography(Hc, fSmall);
    } else {
      // No homography — seed from the mean pixel shift (small-angle model).
      let dx = 0;
      let dy = 0;
      for (const p of adjacent[i].pts) {
        dx += p.ax - p.bx;
        dy += p.ay - p.by;
      }
      dx /= adjacent[i].pts.length;
      dy /= adjacent[i].pts.length;
      rel = expSO3([-dy / fSmall, dx / fSmall, 0]);
    }
    rInit.push(m3Mul(rInit[i], rel));
  }

  progress(0.26, say("Refining alignment…"));
  await tick();
  const capPts = <T,>(arr: T[], max: number): T[] => {
    if (arr.length <= max) return arr;
    const step = arr.length / max;
    const out: T[] = [];
    for (let k = 0; k < max; k++) out.push(arr[Math.floor(k * step)]);
    return out;
  };
  const centerPts = (
    pts: MatchedPair["pts"],
    ai: number,
    bi: number,
  ): BAPair["pts"] =>
    pts.map((p) => ({
      xi: p.ax - smalls[ai].cols / 2,
      yi: p.ay - smalls[ai].rows / 2,
      xj: p.bx - smalls[bi].cols / 2,
      yj: p.by - smalls[bi].rows / 2,
    }));
  const baPairs: BAPair[] = adjacent.map((mp, i) => ({
    i,
    j: i + 1,
    pts: centerPts(capPts(mp.pts, 250), i, i + 1),
  }));
  for (const e of extras)
    baPairs.push({ i: e.i, j: e.j, pts: centerPts(capPts(e.mp.pts, 150), e.i, e.j) });

  // EXIF is a tighter anchor than a homography autocalibration; the k2 prior
  // stops the r⁴ term from standing in for the focal on ground-only matches,
  // while barrel k1 stays essentially free. Every pixel out to the corners is
  // warped, so the lens must map that far one-to-one.
  const ba = bundleAdjust(baPairs, rInit, fSmall, {
    focal: exifF.length ? 0.05 : 0.15,
    k1: 1,
    k2: 0.05,
    frameRadius: Math.max(...smalls.map((s) => Math.hypot(s.cols / 2, s.rows / 2))),
  });
  opts.onDebug?.("geometry", {
    inliers: adjacent.map((mp) => mp.inliers),
    focalSmall: ba.f,
    focalInit: fSmall,
    k1: ba.k1,
    k2: ba.k2,
    rmse: ba.rmse,
  });
  const focalWork = ba.f / smallScale;
  // Self-calibrated radial distortion — normalized coords, so the same k
  // serves the small, low-res and working-resolution warps.
  const k1 = ba.k1;
  const k2 = ba.k2;
  let Rs = ba.R;
  if (ba.rmse > 25) progress(0.3, say("Alignment is approximate — expect soft overlaps"));
  if (opts.straighten) Rs = waveCorrect(Rs);
  const turned = sweepAcross(Rs);
  Rs = turned.Rs;
  const mid = n >> 1;
  Rs = centerYaw(Rs, mid);
  const RTs = Rs.map(m3T);

  // ── 2. Canvas geometry (border samples through the rotation model) ─────────
  // Unwrap each frame's yaw near its predecessor so a wide sweep stays
  // monotonic in u instead of wrapping at ±180°.
  const wrapPi = (a: number): number => {
    const t = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
    return t - Math.PI;
  };
  const yaws: number[] = new Array(n);
  yaws[mid] = wrapPi(yawOf(Rs[mid]));
  for (let i = mid + 1; i < n; i++) yaws[i] = yaws[i - 1] + wrapPi(yawOf(Rs[i]) - yaws[i - 1]);
  for (let i = mid - 1; i >= 0; i--) yaws[i] = yaws[i + 1] + wrapPi(yawOf(Rs[i]) - yaws[i + 1]);

  interface FrameSpan {
    minU: number;
    maxU: number;
    minV: number;
    maxV: number;
    topV: number;
    bottomV: number;
  }
  const EDGE_SAMPLES = 32;
  const spans: FrameSpan[] = sources.map((s, i) => {
    const w = s.width;
    const h = s.height;
    const span: FrameSpan = {
      minU: Infinity, maxU: -Infinity, minV: Infinity, maxV: -Infinity,
      topV: -Infinity, bottomV: Infinity,
    };
    // Canvas v of a border pixel. Border pixels are DISTORTED observations:
    // undo the lens first.
    const sample = (x: number, y: number): number => {
      const und = undistortNorm((x - w / 2) / focalWork, (y - h / 2) / focalWork, k1, k2);
      const ray: Vec3 = [und.x, und.y, 1];
      const d = m3V(Rs[i], ray);
      const th = yaws[i] + wrapPi(Math.atan2(d[0], d[2]) - yaws[i]);
      const u = focalWork * th;
      const v = (focalWork * d[1]) / Math.hypot(d[0], d[2]);
      span.minU = Math.min(span.minU, u);
      span.maxU = Math.max(span.maxU, u);
      span.minV = Math.min(span.minV, v);
      span.maxV = Math.max(span.maxV, v);
      return v;
    };
    const edges: number[][] = [[], [], [], []]; // pixel top, bottom, left, right
    for (let k = 0; k <= EDGE_SAMPLES; k++) {
      const x = (k / EDGE_SAMPLES) * w;
      const y = (k / EDGE_SAMPLES) * h;
      edges[0].push(sample(x, 0));
      edges[1].push(sample(x, h));
      edges[2].push(sample(0, y));
      edges[3].push(sample(w, y));
    }
    // The edges that lie highest and lowest on the canvas: the pixel top and
    // bottom for a frame held level, its sides for one stitched a quarter
    // turn (sweepAcross).
    const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;
    const byHeight = [...edges].sort((a, b) => mean(a) - mean(b));
    span.topV = Math.max(...byHeight[0]);
    span.bottomV = Math.min(...byHeight[3]);
    return span;
  });

  const uOrigin0 = Math.min(...spans.map((s) => s.minU));
  const maxU = Math.max(...spans.map((s) => s.maxU));
  const vOrigin = Math.min(...spans.map((s) => s.minV));
  const maxV = Math.max(...spans.map((s) => s.maxV));
  // Rows every column can rely on: below every frame's curved top edge and
  // above every frame's curved bottom edge.
  const top = Math.max(0, Math.ceil(Math.max(...spans.map((s) => s.topV)) - vOrigin));
  const bottom = Math.floor(Math.min(...spans.map((s) => s.bottomV)) - vOrigin);
  const canvasW0 = Math.ceil(maxU - uOrigin0);
  const canvasH = bottom - top;
  if (canvasH < 32 || canvasW0 < 32)
    throw new Error(say("Stitch failed: frames barely overlap vertically after alignment."));

  // ── 3. Photometry + seams in low-res canvas space ──────────────────────────
  progress(0.32, say("Balancing exposure…"));
  // Low scale keeps mask/gain memory bounded no matter how big the canvas is.
  const LS = Math.min(1 / 8, Math.sqrt(4e6 / (canvasW0 * (maxV - vOrigin))));
  const lw = Math.max(16, Math.round(canvasW0 * LS));
  const lh = Math.max(16, Math.round((maxV - vOrigin) * LS));

  const lowWarps: Mat[] = [];
  const lowCovs: Mat[] = [];
  const lowRadius: Float32Array[] = [];
  for (let i = 0; i < n; i++) {
    const sScale = smalls[i].cols / sources[i].width;
    const { mapX, mapY, radius } = rotCylMaps(
      cv, RTs[i],
      focalWork * LS, uOrigin0 * LS, vOrigin * LS, lw, lh,
      focalWork * sScale, smalls[i].cols, smalls[i].rows, k1, k2,
    );
    const warped = new cv.Mat();
    cv.remap(smalls[i], warped, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0));
    const solid = new cv.Mat(smalls[i].rows, smalls[i].cols, cv.CV_8UC1, new cv.Scalar(255));
    const cov = new cv.Mat();
    cv.remap(solid, cov, mapX, mapY, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
    freeAll(solid, mapX, mapY);
    lowWarps.push(warped);
    lowCovs.push(cov);
    lowRadius.push(radius);
  }
  freeAll(...smalls);

  // Photometric alignment first — always. Every frame is brought to the
  // reference frame's rendition (exposure, response, lens falloff, white
  // balance) before seams are cut or anything is blended, and every strip
  // applies the same baked correction. The scalar estimator (with its EXIF
  // fallback) seeds the fit.
  progress(0.34, say("Matching exposures…"));
  const expGamma = estimateExposureGamma(
    cv,
    lowWarps,
    lowCovs,
    sources.map((s) => s.exposure ?? null),
  );
  const lowPixels = lowWarps.map((m) => new Uint8Array(m.data)); // copies — heap growth detaches views
  const lowCoverage = lowCovs.map((c) => new Uint8Array(c.data));
  const samples = collectSamples(lowPixels, lowCoverage, lowRadius);
  const refExposure = sources[mid].exposure;
  const exifGain = sources.map((s) =>
    refExposure && s.exposure ? Math.pow(refExposure / s.exposure, 1 / EXPOSURE_GAMMA) : null,
  );
  const model = fitPhotometry(samples, n, mid, expGamma, exifGain);
  const gains = fitChannelGains(samples, model, n, mid);
  // One shared exposure for the row that lifts no frame past white.
  const output = holdHighlights(model);
  const corrections = frameCorrections(output, gains);
  const correctedLow: Uint8Array[] = [];
  for (let i = 0; i < n; i++) {
    const corrected = correctPixels(lowPixels[i], lowRadius[i], corrections[i]);
    const out = new Uint8Array(corrected.length);
    for (let p = 0; p < out.length; p++) out[p] = clamp(Math.round(corrected[p]), 0, 255);
    correctedLow.push(out);
    lowWarps[i].delete();
    lowWarps[i] = cv.matFromArray(lh, lw, cv.CV_8UC3, out);
  }
  opts.onDebug?.("photometry", {
    samples: samples.length,
    exposureInit: expGamma,
    curves: output.curves,
    vignette: model.vignette,
    gains,
    mismatchBefore: overlapMismatch(lowPixels, lowCoverage, lw, lh),
    mismatchAfter: overlapMismatch(correctedLow, lowCoverage, lw, lh),
    lowWidth: lw,
    lowHeight: lh,
    lowWarps: correctedLow,
    lowCoverage,
  });

  progress(0.36, say("Finding seams…"));
  // Deghost (seams) is a HYBRID blend: fine pyramid levels take the seam
  // ownership masks (single-source detail — nothing can double), coarse levels
  // take the SAME ownership heavily blurred and renormalized — regions keep
  // their owner (a moved subject leaves no low-frequency ghost) while the tone
  // transition widens into a smooth cross-fade centred on the seam, which the
  // DP already routes through best-agreement territory. Banding is a
  // low-frequency artifact and ghosting a high-frequency one; each level gets
  // the weights that cannot produce its artifact.
  const feathers: Mat[] = lowCovs.map((c) => coverageWeight(cv, c));
  const seamW: Mat[] | null = opts.seams ? seamMasks(cv, lowWarps, lowCovs) : null;
  const seamCoarse: Mat[] | null = seamW ? blurRenormMasks(cv, seamW, lowCovs, lowWarps) : null;
  freeAll(...lowWarps);

  // Trim sweep-end columns whose cropped rows aren't fully covered by any
  // frame (the curved leading/trailing edges) — black wedges otherwise.
  let uOrigin = uOrigin0;
  let canvasW = canvasW0;
  {
    const ly0 = clamp(Math.floor((top + 1) * LS), 0, lh - 1);
    const ly1 = clamp(Math.ceil((bottom - 1) * LS), ly0 + 1, lh);
    const covData = lowCovs.map((c) => new Uint8Array(c.data));
    const colCovered = (lx: number): boolean => {
      for (let ly = ly0; ly < ly1; ly++) {
        let covered = false;
        for (let i = 0; i < n; i++)
          if (covData[i][ly * lw + lx] > 128) {
            covered = true;
            break;
          }
        if (!covered) return false;
      }
      return true;
    };
    let lx0 = 0;
    while (lx0 < lw - 1 && !colCovered(lx0)) lx0++;
    let lx1 = lw - 1;
    while (lx1 > lx0 && !colCovered(lx1)) lx1--;
    // Inset a full low-res pixel each side: the NEAREST-warped coverage can
    // overestimate the very edge by half a low px, which reads as a slim black
    // border on the finished panorama.
    const trim0 = Math.ceil((lx0 + 1) / LS);
    const trim1 = Math.floor(lx1 / LS);
    if (trim1 - trim0 >= 64 && (trim0 > 0 || trim1 < canvasW0)) {
      uOrigin = uOrigin0 + trim0;
      canvasW = trim1 - trim0;
    }
  }

  // ── 4. Strip-by-strip blend ────────────────────────────────────────────────
  const plan = planStrips(canvasW, canvasH, opts.memoryBudget);
  if (!plan)
    throw new Error(
      say("This panorama would be {width} px wide — too wide to blend even in strips. Lower the Working resolution or split the row.", { width: canvasW }),
    );
  const { strips, levels, margin } = plan;
  // Full-res x offset of the trimmed canvas inside the photometry mats' space.
  const xTrim = uOrigin - uOrigin0;

  for (let si = 0; si < strips.length; si++) {
    const strip = strips[si];
    progress(0.4 + 0.5 * (si / strips.length), say("Blending {done}/{total}", { done: si + 1, total: strips.length }));
    const y0 = strip.y + top - margin; // canvas row where the padded strip starts
    const padded = strip.h + 2 * margin;

    const num: (Mat | null)[] = new Array(levels + 1).fill(null);
    const den: (Mat | null)[] = new Array(levels + 1).fill(null);

    // Pass 1: warp and photometrically correct every frame's band, keeping
    // it with its coverage.
    interface StripBand {
      frame: number;
      x0: number;
      x1: number;
      /** 32FC3 over [x0, x1) — float, so a frame lifted to the reference's
       *  exposure keeps its highlight headroom into the 16-bit result. */
      img: Mat;
      /** 8UC1 over [x0, x1): 255 where the frame has content. */
      cov: Mat;
    }
    const bands: StripBand[] = [];
    for (let i = 0; i < n; i++) {
      // Horizontal span this frame can reach on the trimmed canvas.
      const x0 = clamp(Math.floor(spans[i].minU - uOrigin) - 4, 0, canvasW);
      const x1 = clamp(Math.ceil(spans[i].maxU - uOrigin) + 4, 0, canvasW);
      if (x1 - x0 < 4) continue;

      const { mapX, mapY, radius, yMin, yMax } = rotCylMaps(
        cv, RTs[i],
        focalWork, uOrigin + x0, vOrigin + y0, x1 - x0, padded,
        focalWork, sources[i].width, sources[i].height, k1, k2,
      );
      if (!isFinite(yMin) || yMax - yMin < 1) {
        freeAll(mapX, mapY);
        continue;
      }
      const sy = clamp(Math.floor(yMin) - 2, 0, sources[i].height - 1);
      const syEnd = clamp(Math.ceil(yMax) + 2, sy + 1, sources[i].height);
      const srcCrop = await sources[i].decodeRows(sy, syEnd - sy);
      if (sy !== 0) {
        const md = mapY.data32F;
        for (let k = 0; k < md.length; k++) md[k] -= sy;
      }
      // Reflected borders: the outermost covered column interpolates against
      // the border, and a black one would leave a dark hairline along every
      // coverage edge the seam runs near. Beyond coverage the band is
      // replaced by the composite below, so the reflection never shows.
      const band = new cv.Mat();
      cv.remap(srcCrop, band, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
      const solid = new cv.Mat(srcCrop.rows, srcCrop.cols, cv.CV_8UC1, new cv.Scalar(255));
      const cov = new cv.Mat();
      cv.remap(solid, cov, mapX, mapY, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
      freeAll(srcCrop, solid, mapX, mapY);

      // The band's pixels are read before matFromArray allocates (heap
      // growth detaches views).
      const img = cv.matFromArray(
        padded, x1 - x0, cv.CV_32FC3,
        correctPixels(samplesOf(cv, band), radius, corrections[i], to255Scale(cv, band)),
      );
      band.delete();
      bands.push({ frame: i, x0, x1, img, cov });
      await tick();
    }

    // Weights: sampled from the low-res canvas mats with EXACT sub-pixel
    // placement (quantizing the crop to whole low-res pixels shifted the seam
    // masks sideways by up to 1/LS full-res pixels — weight gaps the blend
    // normalization amplifies into brightness bands), confined to the frame's
    // full-res coverage.
    const coverageStrip = (b: StripBand): Mat => {
      const out = new cv.Mat(padded, canvasW, cv.CV_32FC1, new cv.Scalar(0));
      const dst = out.roi(new cv.Rect(b.x0, 0, b.x1 - b.x0, padded));
      b.cov.convertTo(dst, cv.CV_32FC1, 1 / 255);
      dst.delete();
      return out;
    };
    const weightStrip = (source: Mat, stripCov: Mat): Mat => {
      const w = sampleLow(cv, source, LS, xTrim, y0, canvasW, padded);
      cv.multiply(w, stripCov, w);
      return w;
    };

    // The blend's coarse pyramid levels reach tens of pixels past every
    // coverage edge, and what they find there enters the result: black
    // darkens a fringe along the seam, a mirrored border ghosts the frame's
    // own edge. So each frame is extended past its coverage with the mosaic
    // its neighbours make there — every frame then agrees with the others
    // wherever weight can leak, and the leak blends nothing new.
    const compNum = new cv.Mat(padded, canvasW, cv.CV_32FC3, new cv.Scalar(0, 0, 0));
    const compDen = new cv.Mat(padded, canvasW, cv.CV_32FC1, new cv.Scalar(1e-4));
    for (const b of bands) {
      const stripCov = coverageStrip(b);
      const w = weightStrip((seamW ?? feathers)[b.frame], stripCov);
      const span = new cv.Rect(b.x0, 0, b.x1 - b.x0, padded);
      const wRoi = w.roi(span);
      const w3 = triple(cv, wRoi);
      const term = new cv.Mat();
      cv.multiply(b.img, w3, term);
      const numRoi = compNum.roi(span);
      cv.add(numRoi, term, numRoi);
      const denRoi = compDen.roi(span);
      cv.add(denRoi, wRoi, denRoi);
      freeAll(stripCov, w, wRoi, w3, term, numRoi, denRoi);
    }
    const composite = new cv.Mat();
    {
      const den3 = triple(cv, compDen);
      cv.divide(compNum, den3, composite);
      freeAll(den3, compNum, compDen);
    }

    // Pass 2: extend each band with the composite and fold it in.
    for (const b of bands) {
      const strip32 = deepClone(cv, composite);
      {
        const dst = strip32.roi(new cv.Rect(b.x0, 0, b.x1 - b.x0, padded));
        b.img.copyTo(dst, b.cov);
        dst.delete();
      }
      const stripCov = coverageStrip(b);
      const wCoarse = weightStrip((seamCoarse ?? feathers)[b.frame], stripCov);
      const wFine = seamW ? weightStrip(seamW[b.frame], stripCov) : wCoarse;

      foldStrip(cv, strip32, wFine, wCoarse, num, den, levels);
      freeAll(strip32, stripCov, wCoarse);
      if (wFine !== wCoarse) wFine.delete();
      await tick();
    }
    composite.delete();
    for (const b of bands) freeAll(b.img, b.cov);

    const blended = finishStrip(cv, num as Mat[], den as Mat[], levels);
    freeAll(...(num as Mat[]), ...(den as Mat[]));

    const roi = blended.roi(new cv.Rect(0, margin, canvasW, strip.h));
    const u16 = new cv.Mat();
    roi.convertTo(u16, cv.CV_16UC3, 257.0);
    roi.delete();
    blended.delete();
    opts.emitStrip(strip.y, strip.h, canvasW, new Uint16Array(u16.data16U));
    u16.delete();
    await tick();
  }

  freeAll(...lowCovs, ...feathers, ...(seamW ?? []), ...(seamCoarse ?? []));
  progress(0.92, say("Assembling…"));
  return { canvasW, canvasH, quarterTurn: turned.quarterTurn };
}

/** Three copies of a single-channel Mat merged to a 3-channel one. */
function triple(cv: CV, m: Mat): Mat {
  const v = new cv.MatVector();
  v.push_back(m);
  v.push_back(m);
  v.push_back(m);
  const out = new cv.Mat();
  cv.merge(v, out);
  v.delete();
  return out;
}

/** Sample a low-res canvas-space mat (weight/gain, 32F) over a full-res strip
 *  rectangle with exact sub-pixel placement: dst(X,Y) = low(LS·(xFull+X),
 *  LS·(yFull+Y)). warpAffine takes the forward src→dst transform. */
function sampleLow(
  cv: CV,
  low: Mat,
  LS: number,
  xFull: number,
  yFull: number,
  outW: number,
  outH: number,
): Mat {
  const M = new cv.Mat(2, 3, cv.CV_64F);
  M.data64F.set([1 / LS, 0, -xFull, 0, 1 / LS, -yFull]);
  const out = new cv.Mat();
  cv.warpAffine(low, out, M, new cv.Size(outW, outH), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  M.delete();
  return out;
}

/** Remap maps projecting a source frame onto a rectangle of the cylindrical
 *  canvas through its camera rotation: canvas (u,v) → ray [sin(u/f), v/f,
 *  cos(u/f)] → camera coords (Rᵀ) → source pixel. Also returns each canvas
 *  pixel's source-space radius (0 centre … 1 corner; 0 where the frame isn't
 *  sampled) for the lens-falloff correction, and the source-row range
 *  actually sampled, for crop decoding (yMin=∞ when the frame never appears).
 *  `fCanvas`/`uStart`/`vStart` and `fSrc` may be in different pixel scales
 *  (low-res canvas over small sources; full canvas over working sources). */
function rotCylMaps(
  cv: CV,
  RT: Mat3,
  fCanvas: number,
  uStart: number,
  vStart: number,
  outW: number,
  outH: number,
  fSrc: number,
  srcW: number,
  srcH: number,
  k1: number,
  k2: number,
): { mapX: Mat; mapY: Mat; radius: Float32Array; yMin: number; yMax: number } {
  const mapX = new cv.Mat(outH, outW, cv.CV_32FC1);
  const mapY = new cv.Mat(outH, outW, cv.CV_32FC1);
  const radius = new Float32Array(outW * outH);
  const cx = srcW / 2;
  const cy = srcH / 2;
  const halfDiagonal = Math.hypot(cx, cy);
  // The ray's horizontal part depends only on the column — hoist the trig.
  const sinTh = new Float64Array(outW);
  const cosTh = new Float64Array(outW);
  for (let c = 0; c < outW; c++) {
    const th = (uStart + c) / fCanvas;
    sinTh[c] = Math.sin(th);
    cosTh[c] = Math.cos(th);
  }
  const foldR2 = lensFoldRadius(k1, k2) ** 2;
  let yMin = Infinity;
  let yMax = -Infinity;
  // Written through fresh views per row: the radius array is a JS allocation
  // and cannot move the wasm heap, but the map views must not outlive one.
  for (let r = 0; r < outH; r++) {
    const mx = mapX.data32F;
    const my = mapY.data32F;
    const vv = (vStart + r) / fCanvas;
    for (let c = 0; c < outW; c++) {
      const dx = sinTh[c];
      const dz = cosTh[c];
      const px = RT[0] * dx + RT[1] * vv + RT[2] * dz;
      const py = RT[3] * dx + RT[4] * vv + RT[5] * dz;
      const pz = RT[6] * dx + RT[7] * vv + RT[8] * dz;
      const idx = r * outW + c;
      // Past the fold the model turns back and would land on pixels that
      // recorded other rays: those rays have no capture in this frame.
      if (pz < 0.05 || (px * px + py * py) / (pz * pz) >= foldR2) {
        mx[idx] = -1e4;
        my[idx] = -1e4;
        continue;
      }
      // The source frame is a DISTORTED capture — apply the lens forward to
      // land on the pixel that actually recorded this ray.
      const dn = distortNorm(px / pz, py / pz, k1, k2);
      const x = fSrc * dn.x + cx;
      const y = fSrc * dn.y + cy;
      mx[idx] = x;
      my[idx] = y;
      if (x >= -2 && x <= srcW + 2 && y >= -2 && y <= srcH + 2) {
        radius[idx] = Math.hypot(x - cx, y - cy) / halfDiagonal;
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
  }
  return { mapX, mapY, radius, yMin, yMax };
}

/** Pyramid levels [0..crossover) use `weightFine`, the rest `weightCoarse` —
 *  each level normalizes independently, so mixing weight sets is exact. */
function foldStrip(
  cv: CV,
  img32: Mat,
  weightFine: Mat,
  weightCoarse: Mat,
  num: (Mat | null)[],
  den: (Mat | null)[],
  levels: number,
): void {
  const lap = buildLaplacian(cv, img32, levels);
  const fine = buildGaussian(cv, weightFine, levels);
  const sameW = weightCoarse === weightFine;
  const coarse = sameW ? fine : buildGaussian(cv, weightCoarse, levels);
  const crossover = Math.max(1, levels - 2);
  for (let L = 0; L <= levels; L++) {
    const gw = L < crossover ? fine : coarse;
    const w3v = new cv.MatVector();
    w3v.push_back(gw[L]);
    w3v.push_back(gw[L]);
    w3v.push_back(gw[L]);
    const w3 = new cv.Mat();
    cv.merge(w3v, w3);
    const term = new cv.Mat();
    cv.multiply(lap[L], w3, term);
    if (!num[L]) {
      num[L] = deepClone(cv, term); // accumulators — mutated per strip frame
      den[L] = deepClone(cv, gw[L]);
    } else {
      cv.add(num[L]!, term, num[L]!);
      cv.add(den[L]!, gw[L], den[L]!);
    }
    freeAll(w3, term);
    w3v.delete();
  }
  freePyramid(lap);
  freePyramid(fine);
  if (!sameW) freePyramid(coarse);
}

function finishStrip(cv: CV, num: Mat[], den: Mat[], levels: number): Mat {
  const blended: Mat[] = [];
  for (let L = 0; L <= levels; L++) {
    const eps = new cv.Mat(den[L].rows, den[L].cols, cv.CV_32FC1, new cv.Scalar(1e-4));
    cv.add(den[L], eps, den[L]);
    eps.delete();
    const d3v = new cv.MatVector();
    d3v.push_back(den[L]);
    d3v.push_back(den[L]);
    d3v.push_back(den[L]);
    const d3 = new cv.Mat();
    cv.merge(d3v, d3);
    const b = new cv.Mat();
    cv.divide(num[L], d3, b);
    blended.push(b);
    d3.delete();
    d3v.delete();
  }
  const out = collapse(cv, blended);
  freePyramid(blended);
  return out;
}
