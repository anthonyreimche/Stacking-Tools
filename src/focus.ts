// Focus stacking — combine frames shot at different focus distances into one
// all-in-focus image.
//
// Two fusion methods:
//   "detail" — Laplacian-pyramid max-contrast selection (the classic
//     Burt–Adelson multiresolution "PMax"-style fuse): at every pyramid level and
//     pixel, keep the band coefficient from whichever frame has the most local
//     contrast, then collapse. Maximum detail, seam-free.
//   "smooth" — a contrast-weighted average (Helicon's Method A): per-frame
//     sharpness maps drive a soft blend. Less detail but calmer on noise / fine
//     textures.
//
// Alignment (focus breathing shifts scale slightly between frames) is folded into
// the SAME pass as fusion, and frames are pulled through an async PROVIDER rather
// than passed as an array — so only ONE decoded source frame (and one pyramid) is
// resident at a time. Focus stacks are the deep ones (10–50 frames); decoding them
// all upfront at full resolution is what blows the 1 GB wasm heap.
//
// Registration is dense (ECC affine), not keypoint-based: ORB corners vanish
// on defocused slices and the few that survive fit perspective terms to noise,
// warping frames into trapezoids. Each frame registers against its NEIGHBOUR
// in the ramp — adjacent slices share nearly the same blur — and the pairwise
// affines compose out to the middle reference (fusion feeds frames outward
// from it in both directions). Warped frames carry a coverage mask so the
// fuse never selects, or averages in, the area a frame doesn't reach, and each
// frame's brightness is matched to the reference so an aperture-priority
// drift can't blotch the result.

import type { CV, Mat } from "./cv.ts";
import { freeAll, deepClone } from "./mem.ts";
import {
  toGray,
  alignAffineECC,
  affineCompose,
  type Affine,
} from "./align.ts";
import {
  buildLaplacian,
  buildGaussian,
  collapse,
  pyramidLevels,
  freePyramid,
} from "./pyramid.ts";
import { tick, clamp } from "./util.ts";
import { toFloat255 } from "./depth.ts";
import { say } from "./messages.ts";

export type FocusMethod = "detail" | "smooth";

/** Decode frame `index` to a 16UC3 (or 8UC3) Mat. Called exactly once per
 *  index, in fusion order (reference first); the fusion consumes (deletes) the
 *  returned Mat. */
export type FrameProvider = (index: number) => Promise<Mat>;

export interface FocusOptions {
  align: boolean;
  method: FocusMethod;
  /** Odd Gaussian kernel size for the "smooth" method's sharpness map. */
  contrastRadius: number;
  onProgress?: (frac: number, msg: string) => void;
}

/** Per-pixel contrast energy of a float band: sum of squared channels → 32FC1,
 *  lightly blurred so the per-pixel argmax doesn't flip on noise — raw energy
 *  speckles the selection and reads as halos around edges. */
function selectionEnergy(cv: CV, band: Mat): Mat {
  const sq = new cv.Mat();
  cv.multiply(band, band, sq);
  const ch = new cv.MatVector();
  cv.split(sq, ch);
  // Each get() is a new header holding its channel alive until deleted.
  const [r, g, b] = [ch.get(0), ch.get(1), ch.get(2)];
  const energy = deepClone(cv, r); // mutated by the adds below
  cv.add(energy, g, energy);
  cv.add(energy, b, energy);
  freeAll(r, g, b);
  ch.delete();
  sq.delete();
  cv.GaussianBlur(energy, energy, new cv.Size(3, 3), 0);
  return energy;
}

/** Three copies of a single-channel Mat merged to a 3-channel one. */
function triple(cv: CV, m: Mat): Mat {
  const v = new cv.MatVector();
  v.push_back(m); v.push_back(m); v.push_back(m);
  const out = new cv.Mat();
  cv.merge(v, out);
  v.delete();
  return out;
}

/** Warp a frame onto the reference plane at its own depth. Replicated borders
 *  keep the edge from reading as a hard black step (which the contrast
 *  selection would otherwise pick as the sharpest thing in the frame); the
 *  coverage mask says where the frame actually has content. */
function warpAffineFrame(
  cv: CV,
  frame: Mat,
  M: Affine,
  refW: number,
  refH: number,
): { warped: Mat; coverage: Mat } {
  const m23 = new cv.Mat(2, 3, cv.CV_64F);
  m23.data64F.set(M);
  const size = new cv.Size(refW, refH);
  const warped = new cv.Mat();
  cv.warpAffine(frame, warped, m23, size, cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  const solid = new cv.Mat(frame.rows, frame.cols, cv.CV_8UC1, new cv.Scalar(255));
  const coverage = new cv.Mat();
  cv.warpAffine(solid, coverage, m23, size, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
  freeAll(m23, solid);
  return { warped, coverage };
}

interface AlignedFrame {
  /** 32FC3, 0..255, on the reference plane, brightness-matched. */
  mat: Mat;
  /** 32FC1 in 0..1 where the frame has content; null = everywhere. */
  coverage: Mat | null;
  warned: boolean;
}

interface ChainAligner {
  /** Register the reference frame (feed it first; it defines the output plane). */
  setRef(frame: Mat): void;
  /** Restart chaining from the reference (call when switching sweep direction). */
  reset(): void;
  /** Align `frame` onto the reference plane. Consumes the source. Chains
   *  via the previously-fed frame; falls back to a direct reference match,
   *  then to the frame as shot. */
  next(frame: Mat, isRef: boolean): AlignedFrame;
  dispose(): void;
}

/** One aligner per fusion pass. Holds only two greyscale Mats (reference + the
 *  last frame fed) and one composed affine, keeping the lazy-provider memory
 *  profile. When `doAlign` is false it only matches brightness. */
function makeChainAligner(cv: CV, doAlign: boolean): ChainAligner {
  let refGray: Mat | null = null;
  let refW = 0;
  let refH = 0;
  let prevGray: Mat | null = null; // unwarped grey of the last frame fed
  let cum: Affine | null = null; // maps that frame → the reference plane

  /** Reference-matching gain: mean luma over the region both frames cover. */
  const gainFor = (gray: Mat, coverage: Mat | null): number => {
    const mine = coverage ? cv.mean(gray, coverage)[0] : cv.mean(gray)[0];
    const ref = coverage ? cv.mean(refGray!, coverage)[0] : cv.mean(refGray!)[0];
    return mine > 1 ? clamp(ref / mine, 0.5, 2) : 1;
  };
  const toFloat = (rgb: Mat, gain: number): Mat => toFloat255(cv, rgb, gain);

  return {
    setRef(frame) {
      refW = frame.cols;
      refH = frame.rows;
      refGray = toGray(cv, frame);
    },
    reset() {
      prevGray?.delete();
      prevGray = null;
      cum = null;
    },
    next(frame, isRef) {
      if (isRef) {
        const mat = toFloat(frame, 1);
        frame.delete();
        return { mat, coverage: null, warned: false };
      }
      const gray = toGray(cv, frame);
      let M: Affine | null = null;
      let warned = false;
      if (doAlign) {
        const pair = alignAffineECC(cv, prevGray ?? refGray!, gray);
        if (pair) M = cum ? affineCompose(cum, pair.M) : pair.M;
        else M = alignAffineECC(cv, refGray!, gray)?.M ?? null;
        prevGray?.delete();
        prevGray = gray;
        cum = M; // null → the chain restarts from identity at this frame
        warned = !M;
      }
      let mat: Mat;
      let coverage: Mat | null = null;
      if (M) {
        const w = warpAffineFrame(cv, frame, M, refW, refH);
        const warpedGray = toGray(cv, w.warped);
        mat = toFloat(w.warped, gainFor(warpedGray, w.coverage));
        coverage = new cv.Mat();
        w.coverage.convertTo(coverage, cv.CV_32FC1, 1 / 255);
        freeAll(w.warped, w.coverage, warpedGray);
      } else {
        mat = toFloat(frame, gainFor(gray, null));
      }
      if (!doAlign) gray.delete();
      frame.delete();
      return { mat, coverage, warned };
    },
    dispose() {
      refGray?.delete();
      prevGray?.delete();
      refGray = prevGray = null;
      cum = null;
    },
  };
}

/** Fusion feed order: reference first, then outward — up the ramp, then (after a
 *  chain reset) down. Returns the order and the position where the down-sweep
 *  starts. */
function outwardOrder(n: number, refIdx: number): { order: number[]; resetAt: number } {
  const up: number[] = [];
  for (let i = refIdx + 1; i < n; i++) up.push(i);
  const down: number[] = [];
  for (let i = refIdx - 1; i >= 0; i--) down.push(i);
  return { order: [refIdx, ...up, ...down], resetAt: 1 + up.length };
}

/** Detail (max-contrast) fusion, folded frame-by-frame. Frames arrive through the
 *  provider (reference first) and are consumed one at a time. A frame competes
 *  for a pixel only where its coverage reaches; the coarse base is a
 *  coverage-weighted average so a frame's missing corner never darkens it. */
async function fuseDetail(
  cv: CV,
  getFrame: FrameProvider,
  n: number,
  opts: FocusOptions,
): Promise<Mat> {
  const refIdx = n >> 1;
  let levels = 0;

  let fused: Mat[] | null = null; // persistent fused bands + residual accumulator
  const bestEnergy: Mat[] = [];
  let residual: Mat | null = null;
  let residualWeight: Mat | null = null;
  let anyWarn = false;

  const aligner = makeChainAligner(cv, opts.align);
  const { order, resetAt } = outwardOrder(n, refIdx);

  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    if (k === resetAt) aligner.reset(); // down-sweep restarts from the reference
    const frame = await getFrame(i);
    if (i === refIdx) {
      levels = pyramidLevels(frame.cols, frame.rows);
      aligner.setRef(frame);
    }
    const { mat: f32, coverage, warned } = aligner.next(frame, i === refIdx);
    anyWarn = anyWarn || warned;

    const pyr = buildLaplacian(cv, f32, levels);
    f32.delete();
    const covPyr = coverage ? buildGaussian(cv, coverage, levels) : null;
    coverage?.delete();

    if (!fused) {
      // First frame (the reference) seeds the fused bands, per-level best
      // energy and residual. It covers the whole plane by definition.
      fused = [];
      for (let L = 0; L < levels; L++) {
        fused.push(deepClone(cv, pyr[L])); // accumulator — mutated per frame
        bestEnergy.push(selectionEnergy(cv, pyr[L]));
      }
      residual = deepClone(cv, pyr[levels]); // accumulator
      residualWeight = new cv.Mat(residual.rows, residual.cols, cv.CV_32FC1, new cv.Scalar(1));
    } else {
      for (let L = 0; L < levels; L++) {
        const energy = selectionEnergy(cv, pyr[L]);
        if (covPyr) {
          // Outside the frame's reach the band holds replicated-border
          // filler: rule it out of the contest.
          const outside = new cv.Mat();
          cv.threshold(covPyr[L], outside, 0.5, 255, cv.THRESH_BINARY_INV);
          const outside8 = new cv.Mat();
          outside.convertTo(outside8, cv.CV_8U);
          energy.setTo(new cv.Scalar(-1), outside8);
          freeAll(outside, outside8);
        }
        const mask = new cv.Mat();
        cv.compare(energy, bestEnergy[L], mask, cv.CMP_GT); // 8UC1 where sharper
        pyr[L].copyTo(fused[L], mask);
        energy.copyTo(bestEnergy[L], mask);
        freeAll(energy, mask);
      }
      if (covPyr) {
        const w3 = triple(cv, covPyr[levels]);
        const term = new cv.Mat();
        cv.multiply(pyr[levels], w3, term);
        cv.add(residual!, term, residual!);
        cv.add(residualWeight!, covPyr[levels], residualWeight!);
        freeAll(w3, term);
      } else {
        cv.add(residual!, pyr[levels], residual!);
        const one = new cv.Mat(residualWeight!.rows, residualWeight!.cols, cv.CV_32FC1, new cv.Scalar(1));
        cv.add(residualWeight!, one, residualWeight!);
        one.delete();
      }
    }
    freePyramid(pyr);
    if (covPyr) freePyramid(covPyr);

    opts.onProgress?.(0.15 + 0.7 * ((k + 1) / order.length), say("Fusing frame {done}/{total}", { done: k + 1, total: n }));
    await tick();
  }

  // Coverage-weighted average of the coarse residual across frames (low-freq
  // base — averaging avoids the blotchiness hard selection would give it).
  const w3 = triple(cv, residualWeight!);
  const base = new cv.Mat();
  cv.divide(residual!, w3, base);
  freeAll(residual, residualWeight, w3);
  fused![levels] = base;

  const result = collapse(cv, fused!);
  freePyramid(fused!);
  freeAll(...bestEnergy);
  aligner.dispose();
  if (anyWarn)
    opts.onProgress?.(0.9, say("Some frames could not be auto-aligned — used as shot"));
  return result; // 32FC3, 0..255
}

/** Floor of a frame's smooth-fusion weight (squared Laplacian on the 0..255
 *  scale): far below any real contrast, and enough to divide by. */
const SMOOTH_WEIGHT_FLOOR = 1e-6;

/** Smooth (contrast-weighted average) fusion. Frames arrive through the provider,
 *  reference first (a weighted average is order-independent, so reordering is
 *  free) and are consumed one at a time. */
async function fuseSmooth(
  cv: CV,
  getFrame: FrameProvider,
  n: number,
  opts: FocusOptions,
): Promise<Mat> {
  const refIdx = n >> 1;
  const ksize = Math.max(3, opts.contrastRadius | 1); // force odd

  let weightedSum: Mat | null = null;
  let sumW: Mat | null = null;
  let anyWarn = false;

  const aligner = makeChainAligner(cv, opts.align);
  const { order, resetAt } = outwardOrder(n, refIdx);

  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    if (k === resetAt) aligner.reset();
    const frame = await getFrame(i);
    if (i === refIdx) aligner.setRef(frame);
    const { mat: f32, coverage, warned } = aligner.next(frame, i === refIdx);
    anyWarn = anyWarn || warned;

    // Sharpness weight = blurred Laplacian energy (lap²) — no sqrt needed, and
    // squared contrast emphasizes crisp edges, which is exactly what we want.
    const gray = new cv.Mat();
    cv.cvtColor(f32, gray, cv.COLOR_RGB2GRAY);
    const lap = new cv.Mat();
    cv.Laplacian(gray, lap, cv.CV_32F, 3);
    const energy = new cv.Mat();
    cv.multiply(lap, lap, energy);
    const blurred = new cv.Mat();
    cv.GaussianBlur(energy, blurred, new cv.Size(ksize, ksize), 0);
    // Every frame keeps a floor vote, so a region with no contrast in any
    // frame (a clipped area, a smooth 16-bit gradient) averages the frames
    // instead of dividing nothing by the floor and going black.
    const w = new cv.Mat();
    blurred.convertTo(w, cv.CV_32F, 1, SMOOTH_WEIGHT_FLOOR);
    blurred.delete();
    if (coverage) cv.multiply(w, coverage, w); // no vote where the frame has no content

    const w3 = triple(cv, w);
    const contrib = new cv.Mat();
    cv.multiply(f32, w3, contrib);

    if (!weightedSum) {
      weightedSum = deepClone(cv, contrib); // accumulators — mutated per frame
      sumW = deepClone(cv, w);
    } else {
      cv.add(weightedSum, contrib, weightedSum);
      cv.add(sumW!, w, sumW!);
    }
    freeAll(f32, coverage, gray, lap, energy, w, w3, contrib);
    opts.onProgress?.(0.15 + 0.7 * ((k + 1) / n), say("Weighting frame {done}/{total}", { done: k + 1, total: n }));
    await tick();
  }

  const sumW3 = triple(cv, sumW!);
  const result = new cv.Mat();
  cv.divide(weightedSum!, sumW3, result);
  freeAll(weightedSum, sumW, sumW3);
  aligner.dispose();
  if (anyWarn)
    opts.onProgress?.(0.9, say("Some frames could not be auto-aligned — used as shot"));
  return result; // 32FC3, 0..255
}

/** Focus-stack `count` frames pulled through `getFrame` (16UC3 or 8UC3 RGB,
 *  each consumed; registration reads an 8-bit grey proxy, the fusion the full
 *  depth). Returns a 32FC3 hero Mat in 0..255 (caller deletes). The provider
 *  must yield equal-sized frames (the pipeline's provider resizes to the first-
 *  decoded frame). */
export async function focusStack(
  cv: CV,
  getFrame: FrameProvider,
  count: number,
  opts: FocusOptions,
): Promise<Mat> {
  if (count < 2) throw new Error(say("Focus stacking needs at least 2 photos."));
  opts.onProgress?.(0.15, say("Aligning and fusing…"));
  return opts.method === "smooth"
    ? fuseSmooth(cv, getFrame, count, opts)
    : fuseDetail(cv, getFrame, count, opts);
}
