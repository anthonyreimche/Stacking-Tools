// Image alignment primitives shared by focus stacking, HDR and panorama
// stitching: ORB feature detection + Hamming matching with Lowe's ratio test,
// RANSAC homography, brightness normalization for cross-exposure matching, and
// intensity-based ECC affine registration for frames features can't handle
// (defocused focus slices).
//
// All functions are pure cv.Mat operations (no DOM), so they're exercised by the
// Node test suite against the real OpenCV build.

import type { CV, Mat, KeyPointVector, DMatch } from "./cv.ts";
import { freeAll } from "./mem.ts";
import { to255Scale } from "./depth.ts";

/** 8UC1 greyscale from an RGB/RGBA/grey Mat — the 8-bit proxy every feature,
 *  ECC and statistics step reads, 16-bit frames included. Caller deletes. */
export function toGray(cv: CV, mat: Mat): Mat {
  const gray = new cv.Mat();
  const ch = mat.channels();
  if (ch === 1) mat.copyTo(gray);
  else if (ch === 4) cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  else cv.cvtColor(mat, gray, cv.COLOR_RGB2GRAY);
  if (gray.depth() !== cv.CV_8U) {
    const u8 = new cv.Mat();
    gray.convertTo(u8, cv.CV_8U, to255Scale(cv, gray));
    gray.delete();
    return u8;
  }
  return gray;
}

/** Local-contrast normalized copy of an 8UC1 grey for feature detection.
 *  ORB's FAST corners key off absolute intensity steps, so a frame two stops
 *  under its neighbour yields a fraction of the matches; CLAHE equalizes the
 *  local contrast without the frame-wide gain swings a global equalization
 *  gives, and keeps descriptor content comparable across an exposure sweep. */
export function normalizeForFeatures(cv: CV, gray: Mat): Mat {
  const clahe = new cv.CLAHE(3.0, new cv.Size(8, 8));
  const out = new cv.Mat();
  clahe.apply(gray, out);
  clahe.delete();
  return out;
}

export interface Features {
  kp: KeyPointVector;
  desc: Mat;
}

export function detectFeatures(cv: CV, gray: Mat, nfeatures = 4000): Features {
  const orb = new cv.ORB(nfeatures);
  const kp = new cv.KeyPointVector();
  const desc = new cv.Mat();
  const mask = new cv.Mat();
  orb.detectAndCompute(gray, mask, kp, desc);
  mask.delete();
  if (typeof orb.delete === "function") orb.delete();
  return { kp, desc };
}

export function freeFeatures(f: Features): void {
  try {
    f.kp.delete();
  } catch {
    /* gone */
  }
  freeAll(f.desc);
}

/** Ratio-tested matches (query = A, train = B). Returns index pairs. */
export function matchFeatures(
  cv: CV,
  descA: Mat,
  descB: Mat,
  ratio = 0.75,
): { qi: number; ti: number; distance: number }[] {
  if (descA.empty() || descB.empty() || descA.rows < 2 || descB.rows < 2)
    return [];
  const bf = new cv.BFMatcher(cv.NORM_HAMMING, false);
  const knn = new cv.DMatchVectorVector();
  bf.knnMatch(descA, descB, knn, 2);
  const out: { qi: number; ti: number; distance: number }[] = [];
  for (let i = 0; i < knn.size(); i++) {
    const pair = knn.get(i);
    if (pair.size() < 2) {
      pair.delete();
      continue;
    }
    const m: DMatch = pair.get(0);
    const n: DMatch = pair.get(1);
    if (m.distance < ratio * n.distance)
      out.push({ qi: m.queryIdx, ti: m.trainIdx, distance: m.distance });
    pair.delete();
  }
  knn.delete();
  if (typeof bf.delete === "function") bf.delete();
  return out;
}

/** Pack matched keypoint coordinates into two CV_32FC2 point Mats. */
export function matchedPointMats(
  cv: CV,
  kpA: KeyPointVector,
  kpB: KeyPointVector,
  matches: { qi: number; ti: number }[],
): { srcPts: Mat; dstPts: Mat } {
  const n = matches.length;
  const srcPts = new cv.Mat(n, 1, cv.CV_32FC2);
  const dstPts = new cv.Mat(n, 1, cv.CV_32FC2);
  const s = srcPts.data32F;
  const d = dstPts.data32F;
  for (let i = 0; i < n; i++) {
    const a = kpA.get(matches[i].qi).pt;
    const b = kpB.get(matches[i].ti).pt;
    s[i * 2] = a.x;
    s[i * 2 + 1] = a.y;
    d[i * 2] = b.x;
    d[i * 2 + 1] = b.y;
  }
  return { srcPts, dstPts };
}

export interface Homography {
  /** 3×3 CV_64F mapping src → dst. Caller deletes. */
  H: Mat;
  inliers: number;
  total: number;
}

/** RANSAC homography from src points to dst points, or null if degenerate. */
export function findHomographyRansac(
  cv: CV,
  srcPts: Mat,
  dstPts: Mat,
  ransacThresh = 3,
): Homography | null {
  if (srcPts.rows < 4 || dstPts.rows < 4) return null;
  const mask = new cv.Mat();
  const H = cv.findHomography(srcPts, dstPts, cv.RANSAC, ransacThresh, mask);
  if (!H || H.empty() || H.rows !== 3 || H.cols !== 3) {
    freeAll(H, mask);
    return null;
  }
  let inliers = 0;
  for (let i = 0; i < mask.rows; i++) if (mask.data[i]) inliers++;
  const total = mask.rows;
  mask.delete();
  return { H, inliers, total };
}

/** 3×3 matrix product A·B (CV_64F) — homography composition. Caller deletes. */
export function matmul3(cv: CV, a: Mat, b: Mat): Mat {
  const out = new cv.Mat();
  const empty = new cv.Mat();
  cv.gemm(a, b, 1.0, empty, 0.0, out, 0);
  empty.delete();
  return out;
}

/** Estimate a homography mapping `movGray` onto `refGray` via ORB + RANSAC.
 *  Returns the 3×3 Mat (caller deletes) plus the match stats, or null. */
export function homographyBetween(
  cv: CV,
  refGray: Mat,
  movGray: Mat,
  opts: { nfeatures?: number; ratio?: number; ransacThresh?: number } = {},
): Homography | null {
  const fRef = detectFeatures(cv, refGray, opts.nfeatures ?? 4000);
  const fMov = detectFeatures(cv, movGray, opts.nfeatures ?? 4000);
  try {
    const matches = matchFeatures(cv, fMov.desc, fRef.desc, opts.ratio ?? 0.75);
    if (matches.length < 8) return null;
    const { srcPts, dstPts } = matchedPointMats(cv, fMov.kp, fRef.kp, matches);
    try {
      return findHomographyRansac(cv, srcPts, dstPts, opts.ransacThresh ?? 3);
    } finally {
      freeAll(srcPts, dstPts);
    }
  } finally {
    freeFeatures(fRef);
    freeFeatures(fMov);
  }
}

/** Warp `img` into `refSize` using a 3×3 homography (mov → ref). */
export function warpPerspectiveTo(
  cv: CV,
  img: Mat,
  H: Mat,
  refW: number,
  refH: number,
  interpolation?: number,
): Mat {
  const out = new cv.Mat();
  cv.warpPerspective(
    img,
    out,
    H,
    new cv.Size(refW, refH),
    interpolation ?? cv.INTER_LINEAR,
    cv.BORDER_CONSTANT,
    new cv.Scalar(0, 0, 0, 0),
  );
  return out;
}

// ── ECC affine registration ──────────────────────────────────────────────────

/** 2×3 row-major affine [a b tx; c d ty]. */
export type Affine = number[];

export const AFFINE_IDENTITY: Affine = [1, 0, 0, 0, 1, 0];

export function affineInverse(m: Affine): Affine {
  const det = m[0] * m[4] - m[1] * m[3];
  return [
    m[4] / det, -m[1] / det, (m[1] * m[5] - m[4] * m[2]) / det,
    -m[3] / det, m[0] / det, (m[3] * m[2] - m[0] * m[5]) / det,
  ];
}

/** A·B — apply B first, then A. */
export function affineCompose(a: Affine, b: Affine): Affine {
  return [
    a[0] * b[0] + a[1] * b[3], a[0] * b[1] + a[1] * b[4], a[0] * b[2] + a[1] * b[5] + a[2],
    a[3] * b[0] + a[4] * b[3], a[3] * b[1] + a[4] * b[4], a[3] * b[2] + a[4] * b[5] + a[5],
  ];
}

export interface EccResult {
  /** Affine mapping moving-frame pixels onto the reference frame. */
  M: Affine;
  /** Enhanced correlation coefficient at the finest level (1 = identical). */
  cc: number;
}

/** Below this the "alignment" is a fit to noise, not to shared content. */
const ECC_MIN_CC = 0.35;
/** Finest level long edge: sub-pixel accuracy there is a fraction of a pixel
 *  at working resolution, at a small fraction of the cost. */
const ECC_FINE_EDGE = 1200;
const ECC_COARSE_EDGE = 120;

/** Register `movGray` onto `refGray` with a coarse-to-fine affine ECC fit
 *  (Evangelidis & Psarakis). Dense intensity registration is invariant to the
 *  gain/bias drift between shots and, unlike keypoint matching, degrades
 *  gracefully with defocus — the neighbouring slices of a focus stack share
 *  almost the same blur, so chaining pairs keeps every fit in ECC's basin.
 *  Returns null when the pair never converges or the correlation is too weak
 *  to trust. */
export function alignAffineECC(
  cv: CV,
  refGray: Mat,
  movGray: Mat,
  init: Affine = AFFINE_IDENTITY,
): EccResult | null {
  const long = Math.max(refGray.cols, refGray.rows);
  const scales: number[] = [];
  for (let s = Math.min(1, ECC_FINE_EDGE / long); long * s >= ECC_COARSE_EDGE; s /= 2) scales.push(s);
  scales.reverse();
  if (!scales.length) scales.push(1);

  let M = init.slice();
  let cc = 0;
  for (const s of scales) {
    const r = new cv.Mat();
    const m = new cv.Mat();
    if (s < 1) {
      const size = new cv.Size(
        Math.max(8, Math.round(refGray.cols * s)),
        Math.max(8, Math.round(refGray.rows * s)),
      );
      cv.resize(refGray, r, size, 0, 0, cv.INTER_AREA);
      cv.resize(movGray, m, size, 0, 0, cv.INTER_AREA);
    } else {
      refGray.copyTo(r);
      movGray.copyTo(m);
    }
    // ECC's warp maps template (reference) coordinates into the input image.
    const inv = affineInverse(M);
    const warp = new cv.Mat(2, 3, cv.CV_32F);
    warp.data32F.set([inv[0], inv[1], inv[2] * s, inv[3], inv[4], inv[5] * s]);
    const mask = new cv.Mat();
    try {
      const crit = new cv.TermCriteria(cv.TermCriteria_EPS | cv.TermCriteria_COUNT, 60, 1e-6);
      cc = cv.findTransformECC(r, m, warp, cv.MOTION_AFFINE, crit, mask, 5);
      const w = warp.data32F;
      M = affineInverse([w[0], w[1], w[2] / s, w[3], w[4], w[5] / s]);
    } catch {
      return null; // no convergence at this level — the pair shares no usable content
    } finally {
      freeAll(r, m, warp, mask);
    }
  }
  if (!(cc >= ECC_MIN_CC) || M.some((v) => !isFinite(v))) return null;
  return { M, cc };
}
