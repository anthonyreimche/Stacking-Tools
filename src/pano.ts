// Panorama stitching — align overlapping frames and blend them into one wide
// image. This build of OpenCV.js has no high-level cv.Stitcher, so the classic
// pipeline is assembled from primitives:
//
//   1. ORB features + RANSAC homography between each adjacent pair.
//   2. Chain the pairwise homographies to a common (middle) reference plane.
//   3. Compute the output canvas from the transformed frame corners.
//   4. Warp each frame (and a coverage mask) onto the canvas.
//   5. Optional gain compensation (match each frame's exposure to the reference).
//   6. Blend: incremental normalized multi-band (Burt–Adelson) so seams vanish,
//      or a lighter distance-transform feather.
//   7. Crop away the outer empty margins.
//
// Assumes the frames arrive in shooting order (the caller sorts by filename) with
// ~20–40% overlap between neighbours — the normal way panoramas are captured.
//
// Frames are 16UC3: matching, the gain statistics and the seam solve read 8-bit
// proxies, and the homographies and seam masks they produce warp and weight
// the 16-bit frames, blended in float.

import type { CV, Mat } from "./cv.ts";
import { freeAll, deepClone } from "./mem.ts";
import { toGray, normalizeForFeatures, homographyBetween, matmul3 } from "./align.ts";
import {
  buildLaplacian,
  buildGaussian,
  collapse,
  pyramidLevels,
  freePyramid,
} from "./pyramid.ts";
import { tick, clamp, EXPOSURE_GAMMA } from "./util.ts";
import { largestInteriorRect } from "./rect.ts";
import { seamMasks, blurRenormMasks } from "./pano-cyl.ts";
import { bytesPerPixel, to8BitProxy, toFloat255 } from "./depth.ts";
import { panoCanvasBytesPerPx } from "./plan.ts";
import { say } from "./messages.ts";

export type PanoBlend = "multiband" | "feather";

export interface PanoOptions {
  blend: PanoBlend;
  /** Seam-based deghosting: one source frame per pixel, cut where the frames
   *  agree best — removes the double edges a cross-fade leaves. */
  seams?: boolean;
  /** Per-frame LINEAR exposure gains from EXIF (reference / frame exposure) —
   *  compensates auto-exposure steps exactly; applied as gamma-space scalars. */
  exposureGains?: number[];
  /** ORB feature pool for pairwise matching. Default 6000. */
  nfeatures?: number;
  /** Reject canvases larger than this (megapixels) to avoid runaway allocation. */
  maxCanvasMP: number;
  /** Wasm heap budget (bytes). Once the true post-warp canvas size is known the
   *  stitcher re-checks memory against it — perspective warps can expand the
   *  canvas well past what any pre-alignment estimate saw. 0 disables. */
  memoryBudget?: number;
  onProgress?: (frac: number, msg: string) => void;
}

function invert(cv: CV, m: Mat): Mat {
  const out = new cv.Mat();
  cv.invert(m, out, cv.DECOMP_LU ?? 1);
  return out;
}

function eye3(cv: CV): Mat {
  return cv.Mat.eye(3, 3, cv.CV_64F);
}

/** Transform the four corners of a w×h frame by homography H → [x,y] pairs. */
function transformedCorners(cv: CV, H: Mat, w: number, h: number): number[][] {
  const src = new cv.Mat(4, 1, cv.CV_32FC2);
  const s = src.data32F;
  s.set([0, 0, w, 0, w, h, 0, h]);
  const dst = new cv.Mat();
  // perspectiveTransform wants the same depth for points and matrix.
  const H32 = new cv.Mat();
  H.convertTo(H32, cv.CV_32F);
  cv.perspectiveTransform(src, dst, H32);
  const out: number[][] = [];
  for (let i = 0; i < 4; i++) out.push([dst.data32F[i * 2], dst.data32F[i * 2 + 1]]);
  freeAll(src, dst, H32);
  return out;
}

/** Mean luminance (0..255) of a frame over a downscaled sample (cheap gain stat). */
function meanLuma(cv: CV, frame: Mat): number {
  const small = new cv.Mat();
  const size = new cv.Size(
    Math.max(1, Math.round(frame.cols / 8)),
    Math.max(1, Math.round(frame.rows / 8)),
  );
  cv.resize(frame, small, size, 0, 0, cv.INTER_AREA);
  const gray = toGray(cv, small);
  const m = cv.mean(gray); // Scalar
  const v = m[0];
  freeAll(small, gray);
  return v;
}

/** Warp a frame (optionally gain-scaled) to 32FC3 0..255 on the canvas, plus its
 *  distance-transform weight (32FC1, high in the interior, 0 at edges). */
function warpFrameAndWeight(
  cv: CV,
  frame: Mat,
  W: Mat,
  canvasW: number,
  canvasH: number,
  gain: number,
): { warped: Mat; weight: Mat } {
  const f32 = toFloat255(cv, frame, gain);
  const warped = new cv.Mat();
  cv.warpPerspective(
    f32,
    warped,
    W,
    new cv.Size(canvasW, canvasH),
    cv.INTER_LINEAR,
    cv.BORDER_CONSTANT,
    new cv.Scalar(0, 0, 0),
  );
  f32.delete();

  // Coverage: warp a solid mask, threshold, distance-transform → feather weight.
  const solid = new cv.Mat(frame.rows, frame.cols, cv.CV_8UC1, new cv.Scalar(255));
  const covF = new cv.Mat();
  cv.warpPerspective(
    solid,
    covF,
    W,
    new cv.Size(canvasW, canvasH),
    cv.INTER_NEAREST,
    cv.BORDER_CONSTANT,
    new cv.Scalar(0),
  );
  solid.delete();
  const covBin = new cv.Mat();
  cv.threshold(covF, covBin, 1, 255, cv.THRESH_BINARY);
  const weight = new cv.Mat();
  cv.distanceTransform(covBin, weight, cv.DIST_L2, 3);
  freeAll(covF, covBin);
  return { warped, weight };
}

/** Fold one warped frame into the multi-band accumulators (num/den pyramids).
 *  Levels [0..crossover) take `weightFine`, the rest `weightCoarse` — with
 *  seams on, fine detail is single-source (nothing doubles) while the coarse
 *  tone cross-fades (nothing bands); each level normalizes independently, so
 *  mixing weight sets is exact. */
function foldMultiband(
  cv: CV,
  warped: Mat,
  weightFine: Mat,
  weightCoarse: Mat,
  levels: number,
  num: (Mat | null)[],
  den: (Mat | null)[],
): void {
  const lap = buildLaplacian(cv, warped, levels); // 32FC3, length levels+1
  const fine = buildGaussian(cv, weightFine, levels); // 32FC1, length levels+1
  const sameW = weightCoarse === weightFine;
  const coarse = sameW ? fine : buildGaussian(cv, weightCoarse, levels);
  const crossover = Math.max(1, levels - 2);
  for (let L = 0; L <= levels; L++) {
    const gw = L < crossover ? fine : coarse;
    const w3v = new cv.MatVector();
    w3v.push_back(gw[L]); w3v.push_back(gw[L]); w3v.push_back(gw[L]);
    const w3 = new cv.Mat();
    cv.merge(w3v, w3);
    const term = new cv.Mat();
    cv.multiply(lap[L], w3, term);
    if (!num[L]) {
      num[L] = deepClone(cv, term); // accumulators — mutated per frame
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

function finishMultiband(cv: CV, num: Mat[], den: Mat[], levels: number): Mat {
  const blended: Mat[] = [];
  for (let L = 0; L <= levels; L++) {
    const eps = new cv.Mat(den[L].rows, den[L].cols, cv.CV_32FC1, new cv.Scalar(1e-4));
    cv.add(den[L], eps, den[L]);
    eps.delete();
    const d3v = new cv.MatVector();
    d3v.push_back(den[L]); d3v.push_back(den[L]); d3v.push_back(den[L]);
    const d3 = new cv.Mat();
    cv.merge(d3v, d3);
    const b = new cv.Mat();
    cv.divide(num[L], d3, b);
    blended.push(b);
    freeAll(d3);
    d3v.delete();
  }
  const result = collapse(cv, blended);
  freePyramid(blended);
  return result;
}

/** Auto-crop to the largest rectangle of full coverage (Lightroom's Auto
 *  Crop): a perspective-warped pair leaves black wedges at the corners that a
 *  plain bounding-box crop keeps. Falls back to the bounding box when the
 *  interior rectangle would throw away most of the mosaic. */
function autoCrop(cv: CV, img: Mat, coverage: Mat): Mat {
  const bin = new cv.Mat();
  cv.threshold(coverage, bin, 0.5, 255, cv.THRESH_BINARY);
  const bin8 = new cv.Mat();
  bin.convertTo(bin8, cv.CV_8U);
  bin.delete();
  const bbox = cv.boundingRect(bin8);
  if (bbox.width <= 0 || bbox.height <= 0) {
    bin8.delete();
    return deepClone(cv, img);
  }

  // Interior rectangle on a bounded-size mask.
  const scale = Math.min(1, Math.sqrt(1.5e6 / (bin8.cols * bin8.rows)));
  const mw = Math.max(2, Math.round(bin8.cols * scale));
  const mh = Math.max(2, Math.round(bin8.rows * scale));
  const small = new cv.Mat();
  cv.resize(bin8, small, new cv.Size(mw, mh), 0, 0, cv.INTER_AREA);
  const mask = new Uint8Array(small.data); // copy — heap growth detaches views
  small.delete();
  bin8.delete();
  // 250: only fully-covered low-res pixels count — a 90%-covered edge pixel
  // still holds a sliver of black border at full resolution.
  const r = largestInteriorRect(mask, mw, mh, 250);

  // Inset against resampling slop, back to full px.
  const inset = 2;
  let rect = new cv.Rect(
    Math.round((r.x + inset) / scale),
    Math.round((r.y + inset) / scale),
    Math.round(Math.max(0, r.w - 2 * inset) / scale),
    Math.round(Math.max(0, r.h - 2 * inset) / scale),
  );
  const minArea = 0.35 * bbox.width * bbox.height;
  if (rect.width * rect.height < minArea) rect = bbox; // degenerate mask — keep everything
  rect.x = clamp(rect.x, 0, img.cols - 1);
  rect.y = clamp(rect.y, 0, img.rows - 1);
  rect.width = clamp(rect.width, 1, img.cols - rect.x);
  rect.height = clamp(rect.height, 1, img.rows - rect.y);

  const roi = img.roi(rect);
  const out = deepClone(cv, roi); // a shallow clone would pin the whole canvas
  roi.delete();
  return out;
}

/** Stitch `frames` (16UC3 or 8UC3 RGB, in shooting order). Returns a 32FC3 hero
 *  Mat in 0..255 (caller deletes). Does NOT consume `frames`. */
export async function stitchPanorama(
  cv: CV,
  frames: Mat[],
  opts: PanoOptions,
): Promise<Mat> {
  const n = frames.length;
  if (n < 2) throw new Error(say("Panorama stitching needs at least 2 photos."));

  opts.onProgress?.(0.15, say("Detecting overlaps…"));
  // Local-contrast normalized greys keep the corner supply steady across an
  // auto-exposure sweep (see normalizeForFeatures).
  const grays = frames.map((f) => {
    const gray = toGray(cv, f);
    const norm = normalizeForFeatures(cv, gray);
    gray.delete();
    return norm;
  });

  // 1–2. Pairwise homographies (i+1 → i), then cumulative to frame 0.
  const cumulative: Mat[] = [eye3(cv)];
  try {
    for (let i = 0; i < n - 1; i++) {
      const homo = homographyBetween(cv, grays[i], grays[i + 1], {
        nfeatures: opts.nfeatures ?? 6000,
      });
      if (!homo || homo.inliers < 20) {
        if (homo) homo.H.delete();
        throw new Error(
          say("Couldn't find enough overlap between image {first} and {second}. Ensure the photos are in order and overlap by ~30%.", {
            first: i + 1,
            second: i + 2,
          }),
        );
      }
      const next = matmul3(cv, cumulative[i], homo.H); // maps (i+1) → 0
      homo.H.delete();
      cumulative.push(next);
      opts.onProgress?.(0.15 + 0.15 * ((i + 1) / (n - 1)), say("Matching {done}/{total}", { done: i + 1, total: n - 1 }));
      await tick();
    }
  } finally {
    freeAll(...grays);
  }

  // 3. Reference = middle frame; Href[j] maps frame j → reference plane.
  const m = n >> 1;
  const cmInv = invert(cv, cumulative[m]);
  const href = cumulative.map((c) => matmul3(cv, cmInv, c));
  cmInv.delete();
  freeAll(...cumulative);

  // Canvas bounds from all transformed corners.
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let j = 0; j < n; j++) {
    for (const [x, y] of transformedCorners(cv, href[j], frames[j].cols, frames[j].rows)) {
      minX = Math.min(minX, x); minY = Math.min(minY, y);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
    }
  }
  const canvasW = Math.ceil(maxX - minX);
  const canvasH = Math.ceil(maxY - minY);
  if (!isFinite(canvasW) || !isFinite(canvasH) || canvasW < 1 || canvasH < 1) {
    freeAll(...href);
    throw new Error(say("Stitch failed: degenerate alignment produced an invalid canvas."));
  }
  if ((canvasW * canvasH) / 1e6 > opts.maxCanvasMP) {
    freeAll(...href);
    throw new Error(
      say("Panorama canvas would be {size} MP (limit {limit} MP). Lower the processing size or select fewer frames.", {
        size: (canvasW * canvasH / 1e6).toFixed(0),
        limit: opts.maxCanvasMP,
      }),
    );
  }
  if (opts.memoryBudget) {
    const canvasPx = canvasW * canvasH;
    const srcBytes = frames.reduce((a, f) => a + f.cols * f.rows * bytesPerPixel(cv, f), 0);
    const needed = canvasPx * panoCanvasBytesPerPx(opts.blend) + srcBytes;
    if (needed > opts.memoryBudget) {
      freeAll(...href);
      const mp = (canvasPx / 1e6).toFixed(0);
      throw new Error(
        opts.blend === "multiband"
          ? say("After alignment the panorama canvas is {size} MP — too large to blend in memory. Try the Feather blend, or a lower Working resolution.", { size: mp })
          : say("After alignment the panorama canvas is {size} MP — too large to blend in memory. Lower the Working resolution and try again.", { size: mp }),
      );
    }
  }

  // Translate so the top-left corner sits at (0,0): W_j = T · Href_j.
  const T = eye3(cv);
  T.data64F[2] = -minX;
  T.data64F[5] = -minY;
  const warpMats = href.map((h) => matmul3(cv, T, h));
  T.delete();
  freeAll(...href);

  // 5. Photometry — always on. EXIF exposure compensation first (a linear gain
  //    is exactly a gamma-space multiply by g^(1/γ)), then the mean-luma
  //    residual on the compensated frames.
  const expGamma = (opts.exposureGains ?? new Array<number>(n).fill(1)).map((g) =>
    Math.pow(g, 1 / EXPOSURE_GAMMA),
  );
  const gains = expGamma.slice();
  {
    const refMean = (meanLuma(cv, frames[m]) || 1) * expGamma[m];
    for (let j = 0; j < n; j++) {
      const mj = (meanLuma(cv, frames[j]) || refMean / expGamma[j]) * expGamma[j];
      gains[j] = expGamma[j] * clamp(refMean / mj, 0.5, 2.0);
    }
  }

  // Seam-based deghosting: ownership masks solved at low resolution on the
  // gain-corrected warps, upsampled as blend weights — every pixel then comes
  // from exactly one frame instead of a ghost-prone cross-fade.
  let seamWeights: Mat[] | null = null;
  let seamCoarseW: Mat[] | null = null;
  if (opts.seams) {
    const LSW = Math.min(1, Math.sqrt(4e6 / (canvasW * canvasH)));
    const lw = Math.max(16, Math.round(canvasW * LSW));
    const lh = Math.max(16, Math.round(canvasH * LSW));
    const S = eye3(cv);
    S.data64F[0] = LSW;
    S.data64F[4] = LSW;
    const lowWarps: Mat[] = [];
    const lowCovs: Mat[] = [];
    for (let j = 0; j < n; j++) {
      const M = matmul3(cv, S, warpMats[j]);
      const g8 = to8BitProxy(cv, frames[j], gains[j]); // seam cost sees corrected pixels
      const warped = new cv.Mat();
      cv.warpPerspective(g8, warped, M, new cv.Size(lw, lh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0));
      g8.delete();
      const solid = new cv.Mat(frames[j].rows, frames[j].cols, cv.CV_8UC1, new cv.Scalar(255));
      const cov = new cv.Mat();
      cv.warpPerspective(solid, cov, M, new cv.Size(lw, lh), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
      freeAll(solid, M);
      lowWarps.push(warped);
      lowCovs.push(cov);
    }
    seamWeights = seamMasks(cv, lowWarps, lowCovs);
    seamCoarseW = blurRenormMasks(cv, seamWeights, lowCovs, lowWarps);
    freeAll(...lowWarps, ...lowCovs);
    S.delete();
  }

  // 4 + 6. Warp and blend, one frame at a time.
  const levels = pyramidLevels(canvasW, canvasH);
  const useMB = opts.blend === "multiband";
  const num: (Mat | null)[] = new Array(levels + 1).fill(null);
  const den: (Mat | null)[] = new Array(levels + 1).fill(null);
  let weightedSum: Mat | null = null;
  let sumW: Mat | null = null;
  const coverage = new cv.Mat(canvasH, canvasW, cv.CV_32FC1, new cv.Scalar(0));

  for (let j = 0; j < n; j++) {
    const { warped, weight: featherW } = warpFrameAndWeight(
      cv, frames[j], warpMats[j], canvasW, canvasH, gains[j],
    );
    let weight = featherW;
    let coarseW = featherW;
    if (seamWeights && seamCoarseW) {
      const up = new cv.Mat();
      cv.resize(seamWeights[j], up, new cv.Size(canvasW, canvasH), 0, 0, cv.INTER_LINEAR);
      weight = up; // fine levels: single-source ownership
      const upC = new cv.Mat();
      cv.resize(seamCoarseW[j], upC, new cv.Size(canvasW, canvasH), 0, 0, cv.INTER_LINEAR);
      featherW.delete();
      coarseW = upC; // coarse levels: widened ownership — smooth, unghostable
    }
    cv.add(coverage, weight, coverage);

    if (useMB) {
      foldMultiband(cv, warped, weight, coarseW, levels, num, den);
    } else {
      const w3v = new cv.MatVector();
      w3v.push_back(weight); w3v.push_back(weight); w3v.push_back(weight);
      const w3 = new cv.Mat();
      cv.merge(w3v, w3);
      const contrib = new cv.Mat();
      cv.multiply(warped, w3, contrib);
      if (!weightedSum) { weightedSum = deepClone(cv, contrib); sumW = deepClone(cv, weight); }
      else { cv.add(weightedSum, contrib, weightedSum); cv.add(sumW!, weight, sumW!); }
      freeAll(w3, contrib);
      w3v.delete();
    }
    freeAll(warped, weight);
    if (coarseW !== weight) coarseW.delete();
    opts.onProgress?.(0.35 + 0.5 * ((j + 1) / n), say("Blending {done}/{total}", { done: j + 1, total: n }));
    await tick();
  }
  if (seamWeights) freeAll(...seamWeights);
  if (seamCoarseW) freeAll(...seamCoarseW);
  freeAll(...warpMats);

  opts.onProgress?.(0.9, say("Collapsing blend…"));
  await tick();

  let blended: Mat;
  if (useMB) {
    blended = finishMultiband(cv, num as Mat[], den as Mat[], levels);
    freeAll(...(num as Mat[]), ...(den as Mat[]));
  } else {
    const eps = new cv.Mat(sumW!.rows, sumW!.cols, cv.CV_32FC1, new cv.Scalar(1e-4));
    cv.add(sumW!, eps, sumW!);
    eps.delete();
    const w3v = new cv.MatVector();
    w3v.push_back(sumW!); w3v.push_back(sumW!); w3v.push_back(sumW!);
    const w3 = new cv.Mat();
    cv.merge(w3v, w3);
    blended = new cv.Mat();
    cv.divide(weightedSum!, w3, blended);
    freeAll(weightedSum, sumW, w3);
    w3v.delete();
  }

  const cropped = autoCrop(cv, blended, coverage);
  freeAll(blended, coverage);
  return cropped; // 32FC3, 0..255
}
