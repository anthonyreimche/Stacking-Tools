// HDR merge — combine an exposure bracket into one image.
//
//   "fusion"   — Mertens exposure fusion (the default). No camera-response or
//     exposure-time data needed; blends the well-exposed regions of each frame via
//     a Laplacian pyramid weighted by contrast, saturation and well-exposedness.
//     Produces a ready-to-use, tone-mapping-free result — robust and the right
//     choice for almost everyone.
//   "radiance" — Debevec radiance recovery + a global tonemap. Reconstructs a true
//     HDR radiance map from the frames and their exposure times, then tone-maps it.
//     Needs valid EXIF shutter speeds; falls back to fusion when they're missing.
//
// Frames are first put in EXPOSURE order (EXIF, else measured brightness):
// cameras write brackets as 0 / − / +, and everything below — the alignment
// chain, the deghost reference, the radiance response — assumes the middle
// frame is the middle exposure and neighbours are one step apart.
//
// Handheld brackets are aligned next. This OpenCV.js build's AlignMTB bindings
// are unusable (the 2-arg overload isn't exposed and the 4-arg base is a no-op for
// MTB), so alignment is done with ORB homography on histogram-equalized greys.
// Frames are matched to their ADJACENT frame (the closest exposure, where features
// actually correspond) and the pairwise homographies are composed out to the middle
// reference — matching a ±3 EV end frame straight to the middle is what used to
// fail on real brackets.
//
// Deghosting: Mertens fusion averages across frames, so anything that moved
// between exposures ghosts. Before fusing, each frame is compared against the
// reference at matched brightness; where they disagree beyond the chosen
// threshold, the frame's content is replaced with exposure-matched reference
// content (classic reference-based deghosting, which leaves the fusion's own
// weighting untouched). Brightness matching is a per-value HISTOGRAM LUT, not a
// scalar gain: rendered frames carry a tone curve, and no single multiplier
// matches highlights and shadows simultaneously — the mismatch either misses
// real motion or flags half the static frame. Clipped regions are excluded so
// blown highlights and blocked shadows don't read as motion.
//
// BIT DEPTH: frames arrive as 16UC3. Alignment, exposure order and the deghost
// motion mask read 8-bit grey proxies; the warps and the mask's replacement
// work on the 16-bit frames, and so does the exposure fusion. Debevec's
// calibration only takes 8-bit codes, so the response is solved on proxies and
// the radiance merge, a short weighted sum, runs here on the 16-bit samples.

import type { CV, Mat, MatVector } from "./cv.ts";
import { freeAll } from "./mem.ts";
import { toGray, homographyBetween, warpPerspectiveTo, matmul3 } from "./align.ts";
import { isExposureBracket, tick } from "./util.ts";
import { samplesOf, to255Scale, to8BitProxy, toFloat255 } from "./depth.ts";
import { say } from "./messages.ts";

export type HdrMethod = "fusion" | "radiance";
export type ToneMapper = "reinhard" | "drago" | "mantiuk";
export type DeghostLevel = "off" | "low" | "medium" | "high";

export interface HdrOptions {
  align: boolean;
  method: HdrMethod;
  tonemap: ToneMapper;
  /** Ghost-removal strength: how readily motion is replaced with reference
   *  content. Off = plain fusion (tripod / static scenes). */
  deghost?: DeghostLevel;
  /** Per-frame exposure times in seconds (radiance mode, exposure ordering). */
  exposureTimes?: (number | null)[];
  /** Free each input frame as soon as the merge has what it needs from it
   *  (after alignment or deghosting copies it), so a bracket is never held
   *  twice. The caller must not use `frames` afterwards. */
  release?: boolean;
  onProgress?: (frac: number, msg: string) => void;
}

function toVector(cv: CV, frames: Mat[]): MatVector {
  const v = new cv.MatVector();
  for (const f of frames) v.push_back(f);
  return v;
}

function equalizedGray(cv: CV, frame: Mat): Mat {
  const gray = toGray(cv, frame);
  const eq = new cv.Mat();
  cv.equalizeHist(gray, eq);
  gray.delete();
  return eq;
}

/** Frame indices from darkest to brightest: by EXIF exposure time when every
 *  frame has one, else by mean luma (a bracket's shutter ladder and its
 *  brightness ladder agree, so either ordering is the exposure order). */
export function exposureOrder(cv: CV, frames: Mat[], times?: (number | null)[]): number[] {
  const idx = frames.map((_, i) => i);
  const usable = times && times.length === frames.length && times.every((t) => t != null && isFinite(t) && t > 0);
  if (usable) return idx.sort((a, b) => times![a]! - times![b]!);
  const lumas = frames.map((f) => {
    const g = toGray(cv, f);
    const m = cv.mean(g)[0];
    g.delete();
    return m;
  });
  return idx.sort((a, b) => lumas[a] - lumas[b]);
}

const MIN_INLIERS = 12;

/** Align an exposure bracket to its middle frame. Each frame is matched to its
 *  neighbour (the closest exposure) on equalized greys and the pairwise
 *  homographies compose out to the reference; a broken pair falls back to a
 *  direct match against the reference. Returns fresh frames at the input
 *  depth (caller frees); originals untouched. */
function alignExposures(
  cv: CV,
  frames: Mat[],
  onWarn: (n: number) => void,
  release = false,
): Mat[] {
  const n = frames.length;
  const refIdx = n >> 1;
  const eq = frames.map((f) => equalizedGray(cv, f));
  const refW = frames[refIdx].cols;
  const refH = frames[refIdx].rows;
  const out: Mat[] = new Array(n);
  out[refIdx] = frames[refIdx].clone();
  let warned = 0;

  for (const dir of [1, -1] as const) {
    // cum maps the previously-aligned frame in this direction → reference plane
    // (null = identity, either at the reference itself or after a broken chain).
    let cum: Mat | null = null;
    for (let i = refIdx + dir; i >= 0 && i < n; i += dir) {
      const pair = homographyBetween(cv, eq[i - dir], eq[i], { nfeatures: 4000 });
      let H: Mat | null = null;
      if (pair && pair.inliers >= MIN_INLIERS) {
        H = cum ? matmul3(cv, cum, pair.H) : pair.H.clone();
      } else {
        const direct = homographyBetween(cv, eq[refIdx], eq[i], { nfeatures: 4000 });
        if (direct && direct.inliers >= MIN_INLIERS) H = direct.H.clone();
        if (direct) direct.H.delete();
      }
      if (pair) pair.H.delete();
      cum?.delete();
      cum = H; // next pair composes onto this frame's transform
      if (H) {
        out[i] = warpPerspectiveTo(cv, frames[i], H, refW, refH, cv.INTER_LINEAR);
      } else {
        out[i] = frames[i].clone(); // couldn't align — use as shot
        warned++;
      }
      // Matching runs on the greys, so the frame itself is done with.
      if (release) frames[i].delete();
    }
    cum?.delete();
  }
  freeAll(...eq);
  if (warned) onWarn(warned);
  return out;
}

// ── Deghosting ───────────────────────────────────────────────────────────────
// Luma difference (0..255, at matched brightness) above which a pixel counts as
// motion. Lower = more aggressive replacement.
const DEGHOST_THRESH: Record<Exclude<DeghostLevel, "off">, number> = {
  low: 48,
  medium: 32,
  high: 20,
};

/** Monotone LUTs between two luma populations by CDF matching: `fwd` maps a
 *  src value to the ref value at the same quantile, `inv` the reverse. Exact
 *  display-referred brightness matching regardless of the renders' tone curve. */
export function histogramMatchLUT(
  src: ArrayLike<number>,
  ref: ArrayLike<number>,
): { fwd: Uint8Array; inv: Uint8Array } {
  const hs = new Float64Array(256);
  const hr = new Float64Array(256);
  for (let i = 0; i < src.length; i++) hs[src[i]]++;
  for (let i = 0; i < ref.length; i++) hr[ref[i]]++;
  for (let v = 1; v < 256; v++) {
    hs[v] += hs[v - 1];
    hr[v] += hr[v - 1];
  }
  const totS = hs[255] || 1;
  const totR = hr[255] || 1;
  const fwd = new Uint8Array(256);
  const inv = new Uint8Array(256);
  let j = 0;
  for (let v = 0; v < 256; v++) {
    const q = hs[v] / totS;
    while (j < 255 && hr[j] / totR < q) j++;
    fwd[v] = j;
  }
  j = 0;
  for (let v = 0; v < 256; v++) {
    const q = hr[v] / totR;
    while (j < 255 && hs[j] / totS < q) j++;
    inv[v] = j;
  }
  return { fwd, inv };
}

/** A CDF-matched LUT is a staircase wherever either histogram is sparse; used
 *  as a per-pixel gain it turns neighbouring luma levels into different gains
 *  and speckles textured regions. Smooth it (monotonicity preserved) before
 *  it drives a gain. */
function smoothLUT(lut: Uint8Array, radius = 4): Float32Array {
  const out = new Float32Array(256);
  for (let v = 0; v < 256; v++) {
    let s = 0;
    let c = 0;
    for (let d = -radius; d <= radius; d++) {
      const u = v + d;
      if (u >= 0 && u < 256) {
        s += lut[u];
        c++;
      }
    }
    out[v] = s / c;
  }
  return out;
}

/** Replace moving content in each frame with exposure-matched reference content.
 *  `frames` are aligned, at any depth; the motion mask and brightness LUTs come
 *  from 8-bit grey proxies and the blend runs on the frames' own samples.
 *  Returns fresh Mats at the input depth (ref cloned, caller frees). */
function deghostFrames(cv: CV, frames: Mat[], level: Exclude<DeghostLevel, "off">): Mat[] {
  const n = frames.length;
  const refIdx = n >> 1;
  const ref = frames[refIdx];
  const thresh = DEGHOST_THRESH[level];
  const rows = ref.rows;
  const cols = ref.cols;

  const refGray = toGray(cv, ref);
  const refData = new Uint8Array(refGray.data); // copy — heap growth detaches views
  const refGrayF = new cv.Mat();
  refGray.convertTo(refGrayF, cv.CV_32F);
  // Where the reference itself is clipped its content can't stand in for
  // anything — those pixels never count as motion.
  const refUsable = new cv.Mat();
  cv.threshold(refGray, refUsable, 249, 255, cv.THRESH_BINARY_INV);

  const out: Mat[] = new Array(n);
  out[refIdx] = ref.clone();
  for (let i = 0; i < n; i++) {
    if (i === refIdx) continue;
    const frame = frames[i];
    const frameGray = toGray(cv, frame);
    const frameData = new Uint8Array(frameGray.data);
    const { fwd, inv } = histogramMatchLUT(frameData, refData);

    // |LUT(frame) − ref| in luma, lightly blurred so sensor noise doesn't trip
    // it. The LUT lands the frame in the reference's exact tonal response.
    const matchedArr = new Float32Array(frameData.length);
    for (let p = 0; p < frameData.length; p++) matchedArr[p] = fwd[frameData[p]];
    const matched = cv.matFromArray(rows, cols, cv.CV_32FC1, matchedArr);
    const diff = new cv.Mat();
    cv.absdiff(matched, refGrayF, diff);
    cv.GaussianBlur(diff, diff, new cv.Size(5, 5), 0);

    // Motion candidates, minus regions where either frame is clipped in its OWN
    // exposure — a blown highlight legitimately disagrees with the reference
    // and must not count as motion.
    const motion = new cv.Mat();
    cv.threshold(diff, motion, thresh, 255, cv.THRESH_BINARY);
    const motion8 = new cv.Mat();
    motion.convertTo(motion8, cv.CV_8U);
    const frameUsable = new cv.Mat();
    cv.threshold(frameGray, frameUsable, 249, 255, cv.THRESH_BINARY_INV);
    cv.bitwise_and(motion8, frameUsable, motion8);
    cv.bitwise_and(motion8, refUsable, motion8);
    freeAll(frameGray, matched, diff, motion, frameUsable);

    // Grow and soften the mask so replacements blend instead of cutting.
    const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5));
    cv.dilate(motion8, motion8, kernel);
    kernel.delete();
    const alpha = new cv.Mat();
    motion8.convertTo(alpha, cv.CV_32F, 1 / 255);
    motion8.delete();
    cv.GaussianBlur(alpha, alpha, new cv.Size(9, 9), 0);

    // frame' = frame·(1−α) + refAtExposure·α, where refAtExposure scales each
    // reference pixel's RGB by inv(refLuma)/refLuma — the inverse LUT carries
    // the reference into THIS frame's exposure, so Mertens still sees a
    // consistent bracket. Uniform RGB scaling preserves chroma.
    const invSmooth = smoothLUT(inv);
    const scaleArr = new Float32Array(refData.length);
    for (let p = 0; p < refData.length; p++) {
      const rl = refData[p];
      scaleArr[p] = rl > 0 ? invSmooth[rl] / rl : 1;
    }
    const scale1 = cv.matFromArray(rows, cols, cv.CV_32FC1, scaleArr);
    const s3v = new cv.MatVector();
    s3v.push_back(scale1); s3v.push_back(scale1); s3v.push_back(scale1);
    const s3 = new cv.Mat();
    cv.merge(s3v, s3);
    s3v.delete();
    const refF = new cv.Mat();
    ref.convertTo(refF, cv.CV_32FC3);
    const refAtExposure = new cv.Mat();
    cv.multiply(refF, s3, refAtExposure);
    freeAll(scale1, s3, refF);

    const a3v = new cv.MatVector();
    a3v.push_back(alpha); a3v.push_back(alpha); a3v.push_back(alpha);
    const a3 = new cv.Mat();
    cv.merge(a3v, a3);
    a3v.delete();
    const frameF = new cv.Mat();
    frame.convertTo(frameF, cv.CV_32FC3);
    const one = new cv.Mat(a3.rows, a3.cols, cv.CV_32FC3, new cv.Scalar(1, 1, 1));
    const invA = new cv.Mat();
    cv.subtract(one, a3, invA);
    const keep = new cv.Mat();
    cv.multiply(frameF, invA, keep);
    const repl = new cv.Mat();
    cv.multiply(refAtExposure, a3, repl);
    const mixed = new cv.Mat();
    cv.add(keep, repl, mixed);
    const result = new cv.Mat();
    mixed.convertTo(result, frame.type()); // saturating round
    out[i] = result;
    freeAll(alpha, a3, frameF, refAtExposure, one, invA, keep, repl, mixed);
  }
  freeAll(refGray, refGrayF, refUsable);
  return out;
}

/** Scale a [0..1] tonemapped/fused Mat to the pipeline's 0..255 float range. */
function to255(cv: CV, src01: Mat): Mat {
  const out = new cv.Mat();
  src01.convertTo(out, cv.CV_32FC3, 255);
  return out;
}

// ── Exposure fusion ──────────────────────────────────────────────────────────
// Mertens fusion as OpenCV's MergeMertens computes it, with contrast,
// saturation AND well-exposedness all at 1 (OpenCV's constructor default drops
// the exposure term, which lets a near-clipped sky average against a mid-tone
// one), but folded one frame at a time. MergeMertens holds a float copy and a
// weight map of every frame, plus the frame's own pyramids, at once; here a
// first pass sums the weights, a second recomputes each frame's weight,
// normalizes it and adds its weighted Laplacian bands to the result pyramid
// level by level, so only one frame's float data is ever in flight.

/** The frame on 0..1, reached through the 0..255 float scale exactly as
 *  MergeMertens gets there from a 0..255 float frame: in flat areas the
 *  contrast term is rounding noise, and one ulp moves the weights. */
function unitFloat(cv: CV, frame: Mat): Mat {
  const img = toFloat255(cv, frame);
  img.convertTo(img, cv.CV_32F, 1 / 255);
  return img;
}

/** One frame's Mertens weight (32FC1): |Laplacian of grey| × the channels'
 *  standard deviation × Π exp(−(c − ½)² / 0.08), + 1e-12, on 0..1 samples. */
function mertensWeight(cv: CV, frame: Mat): Mat {
  const img = unitFloat(cv, frame);
  const gray = new cv.Mat();
  cv.cvtColor(img, gray, cv.COLOR_RGB2GRAY);
  const ch = new cv.MatVector();
  cv.split(img, ch);
  img.delete();
  const c = [ch.get(0), ch.get(1), ch.get(2)];
  ch.delete();

  const lap = new cv.Mat();
  cv.Laplacian(gray, lap, cv.CV_32F);
  gray.delete();
  const zero = new cv.Mat(lap.rows, lap.cols, cv.CV_32FC1, new cv.Scalar(0));
  const weight = new cv.Mat();
  cv.absdiff(lap, zero, weight); // contrast
  freeAll(lap, zero);

  const mean = new cv.Mat();
  cv.add(c[0], c[1], mean);
  cv.add(mean, c[2], mean);
  mean.convertTo(mean, cv.CV_32F, 1 / 3);
  const saturation = new cv.Mat(mean.rows, mean.cols, cv.CV_32FC1, new cv.Scalar(0));
  const term = new cv.Mat();
  for (const channel of c) {
    cv.subtract(channel, mean, term);
    cv.multiply(term, term, term);
    cv.add(saturation, term, saturation);
  }
  mean.delete();
  cv.sqrt(saturation, saturation);
  cv.multiply(weight, saturation, weight);
  saturation.delete();

  for (const channel of c) {
    channel.convertTo(term, cv.CV_32F, 1, -0.5);
    cv.multiply(term, term, term);
    term.convertTo(term, cv.CV_32F, -1 / 0.08);
    cv.exp(term, term);
    cv.multiply(weight, term, weight);
  }
  freeAll(term, ...c);
  weight.convertTo(weight, cv.CV_32F, 1, 1e-12);
  return weight;
}

/** Pyramid depth MergeMertens uses: ⌊log₂ of the short side⌋, in its float
 *  arithmetic (logf), so an exact power of two lands where it does there. */
function mertensLevels(width: number, height: number): number {
  const f = Math.fround;
  return Math.trunc(f(f(Math.log(f(Math.min(width, height)))) / f(Math.log(2))));
}

/** Exposure-fuse equal-size RGB frames (8U, 16U or 32F on 0..255) into a
 *  32FC3 0..255 image, frame by frame. Matches MergeMertens(1, 1, 1). */
export function fuseExposures(cv: CV, frames: Mat[]): Mat {
  const rows = frames[0].rows;
  const cols = frames[0].cols;
  const weightSum = new cv.Mat(rows, cols, cv.CV_32FC1, new cv.Scalar(0));
  for (const f of frames) {
    const w = mertensWeight(cv, f);
    cv.add(weightSum, w, weightSum);
    w.delete();
  }

  const levels = mertensLevels(cols, rows);
  const result: Mat[] = [];
  for (const f of frames) {
    let w: Mat | null = mertensWeight(cv, f);
    cv.divide(w, weightSum, w);
    let g: Mat | null = unitFloat(cv, f);
    for (let L = 0; L <= levels && g && w; L++) {
      let gNext: Mat | null = null;
      let wNext: Mat | null = null;
      if (L < levels) {
        gNext = new cv.Mat();
        cv.pyrDown(g, gNext);
        const up = new cv.Mat();
        cv.pyrUp(gNext, up, new cv.Size(g.cols, g.rows));
        cv.subtract(g, up, g); // g is now this level's Laplacian band
        up.delete();
        wNext = new cv.Mat();
        cv.pyrDown(w, wNext);
      }
      const w3 = triple(cv, w);
      cv.multiply(g, w3, g);
      w3.delete();
      if (result[L]) {
        cv.add(result[L], g, result[L]);
        g.delete();
      } else result[L] = g;
      w.delete();
      g = gNext;
      w = wNext;
    }
  }
  weightSum.delete();

  for (let L = levels; L > 0; L--) {
    const up = new cv.Mat();
    cv.pyrUp(result[L], up, new cv.Size(result[L - 1].cols, result[L - 1].rows));
    cv.add(result[L - 1], up, result[L - 1]);
    freeAll(up, result[L]);
  }
  const out = to255(cv, result[0]);
  result[0].delete();
  return out;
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

// ── Radiance mode ────────────────────────────────────────────────────────────

/** Display gamma for OpenCV's global operators (their default of 1.0 leaves
 *  the output linear — dark and flat on a monitor). */
const DISPLAY_GAMMA = 2.2;

const srgbEncode = (v: number): number =>
  v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;

/** Reinhard's photographic operator (2002) on LUMINANCE, colour ratios kept
 *  (mildly desaturated in the highlights): the tonal compression a raw editor
 *  would apply, without the per-channel hue shifts of the channel-wise form.
 *  Returns a 32FC3 sRGB-encoded image in 0..1. */
function tonemapPhotographic(cv: CV, hdr: Mat): Mat {
  const d = hdr.data32F;
  const px = hdr.rows * hdr.cols;
  const Y = new Float32Array(px);
  let logSum = 0;
  let count = 0;
  for (let p = 0; p < px; p++) {
    const y = 0.2126 * d[p * 3] + 0.7152 * d[p * 3 + 1] + 0.0722 * d[p * 3 + 2];
    Y[p] = y;
    if (isFinite(y) && y > 0) {
      logSum += Math.log(1e-4 + y);
      count++;
    }
  }
  const key = 0.18;
  const scale = key / Math.exp(logSum / Math.max(1, count));
  // White point: the brightest few pixels burn to white instead of dragging
  // the whole range down.
  const sample: number[] = [];
  for (let p = 0; p < px; p += 7) if (isFinite(Y[p])) sample.push(Y[p] * scale);
  sample.sort((a, b) => a - b);
  const lWhite = Math.max(1.5, sample[Math.floor(sample.length * 0.999)] ?? 1.5);
  const lw2 = lWhite * lWhite;
  const saturation = 0.85;
  const out = new Float32Array(px * 3);
  for (let p = 0; p < px; p++) {
    const y = Y[p];
    if (!(isFinite(y) && y > 0)) continue;
    const l = y * scale;
    const ld = (l * (1 + l / lw2)) / (1 + l);
    for (let ch = 0; ch < 3; ch++) {
      const ratio = Math.max(0, d[p * 3 + ch] / y);
      const lin = Math.pow(ratio, saturation) * ld;
      out[p * 3 + ch] = srgbEncode(Math.min(1, Math.max(0, lin)));
    }
  }
  return cv.matFromArray(hdr.rows, hdr.cols, cv.CV_32FC3, out);
}

function makeTonemap(
  cv: CV,
  which: ToneMapper,
): { process(hdr: Mat, ldr: Mat): void; delete?(): void } | null {
  try {
    if (which === "drago" && typeof cv.TonemapDrago === "function")
      return new cv.TonemapDrago(DISPLAY_GAMMA, 0.7, 0.85);
    if (which === "mantiuk" && typeof cv.TonemapMantiuk === "function")
      return new cv.TonemapMantiuk(DISPLAY_GAMMA, 0.7, 1.0);
  } catch {
    /* fall through to the photographic operator */
  }
  return null;
}

/** Debevec gives zero weight to a value of 255, so a highlight blown in EVERY
 *  frame has no evidence at all and comes out as an undefined mid-grey hole.
 *  Those pixels are brighter than anything recovered: paint them at the
 *  brightest recovered luminance so they burn to white like the sun should. */
function fillBlownHighlights(cv: CV, hdr: Mat, frames: Mat[]): void {
  const px = hdr.rows * hdr.cols;
  const blown = new Uint8Array(px).fill(1);
  for (const f of frames) {
    const g = toGray(cv, f);
    const gd = g.data;
    for (let p = 0; p < px; p++) if (gd[p] < 250) blown[p] = 0;
    g.delete();
  }
  const d = hdr.data32F;
  let peak = 0;
  for (let p = 0; p < px; p++) {
    if (blown[p]) continue;
    const y = 0.2126 * d[p * 3] + 0.7152 * d[p * 3 + 1] + 0.0722 * d[p * 3 + 2];
    if (isFinite(y) && y > peak) peak = y;
  }
  if (peak <= 0) return;
  for (let p = 0; p < px; p++) {
    if (!blown[p]) continue;
    d[p * 3] = peak;
    d[p * 3 + 1] = peak;
    d[p * 3 + 2] = peak;
  }
}

const srgbDecode = (v: number): number =>
  v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);

/** Camera response for the bracket (256×1 CV_32FC3, linear radiance per
 *  code value). Debevec's calibration is solved from a few hundred sample
 *  pixels; anything that contradicts the exposure model — a lamp or a
 *  moving subject landing on a sample — bends whichever channel it hit and
 *  tints the whole merge. The renders share one tone curve across channels,
 *  so the three recovered curves are merged into a single neutral response,
 *  and a curve that still isn't monotone gives way to the sRGB transfer the
 *  renders nominally carry. */
function calibrateResponse(cv: CV, vec: MatVector, timesMat: Mat): Mat {
  const response = new cv.Mat();
  let cal: { process(v: MatVector, r: Mat, t: Mat): void; delete?(): void };
  try {
    cal = new cv.CalibrateDebevec(200, 20, false);
  } catch {
    cal = new cv.CalibrateDebevec();
  }
  cal.process(vec, response, timesMat);
  cal.delete?.();

  const d = response.data32F;
  const neutral = new Float32Array(256);
  let monotone = true;
  for (let z = 0; z < 256; z++) {
    const r = d[z * 3];
    const g = d[z * 3 + 1];
    const b = d[z * 3 + 2];
    if (!(r > 0 && g > 0 && b > 0) || !isFinite(r + g + b)) {
      monotone = false;
      break;
    }
    neutral[z] = Math.exp((Math.log(r) + Math.log(g) + Math.log(b)) / 3);
    if (z > 0 && neutral[z] < neutral[z - 1]) monotone = false;
  }
  if (!monotone) for (let z = 0; z < 256; z++) neutral[z] = srgbDecode(z / 255) + 1e-6;
  for (let z = 0; z < 256; z++) {
    d[z * 3] = neutral[z];
    d[z * 3 + 1] = neutral[z];
    d[z * 3 + 2] = neutral[z];
  }
  return response;
}

/** Debevec's hat weight on the 0..255 code scale, as OpenCV's merge applies it
 *  (0 at both ends, peak at mid-scale). */
const hatWeight = (z: number): number => Math.min(z, 255 - z);

/** Debevec radiance merge on samples of any depth: `frames` hold interleaved
 *  RGB, `scale` brings them to the 0..255 code scale, `response` is the
 *  calibrated 256-entry linear response per channel (interleaved RGB). Matches
 *  OpenCV's MergeDebevec on 8-bit codes (per-pixel weight = mean of the
 *  channels' hat weights, log-domain average), with the log response
 *  interpolated between codes so 16-bit samples keep their extra levels. A
 *  pixel no frame gives any weight is NaN, as OpenCV leaves it. */
export function mergeRadianceLinear(
  frames: ArrayLike<number>[],
  scale: number,
  response: Float32Array,
  times: number[],
): Float32Array {
  const logResponse = Float64Array.from(response, (v) => Math.log(v));
  const logTimes = times.map((t) => Math.log(t));
  const len = frames[0].length;
  const out = new Float32Array(len);
  const logAt = (z: number, c: number): number => {
    const k = Math.min(254, Math.floor(z));
    const f = z - k;
    return logResponse[k * 3 + c] * (1 - f) + logResponse[(k + 1) * 3 + c] * f;
  };
  for (let p = 0; p < len; p += 3) {
    let wSum = 0;
    let r = 0;
    let g = 0;
    let b = 0;
    for (let k = 0; k < frames.length; k++) {
      const d = frames[k];
      const z0 = Math.min(255, Math.max(0, d[p] * scale));
      const z1 = Math.min(255, Math.max(0, d[p + 1] * scale));
      const z2 = Math.min(255, Math.max(0, d[p + 2] * scale));
      const w = (hatWeight(z0) + hatWeight(z1) + hatWeight(z2)) / 3;
      r += w * (logAt(z0, 0) - logTimes[k]);
      g += w * (logAt(z1, 1) - logTimes[k]);
      b += w * (logAt(z2, 2) - logTimes[k]);
      wSum += w;
    }
    out[p] = Math.exp(r / wSum);
    out[p + 1] = Math.exp(g / wSum);
    out[p + 2] = Math.exp(b / wSum);
  }
  return out;
}

function mergeRadiance(
  cv: CV,
  frames: Mat[],
  times: number[],
  which: ToneMapper,
): Mat {
  const timesMat = new cv.Mat(times.length, 1, cv.CV_32F);
  for (let i = 0; i < times.length; i++) timesMat.data32F[i] = times[i];

  const proxies = frames.map((f) => (f.depth() === cv.CV_8U ? f : to8BitProxy(cv, f)));
  const vec = toVector(cv, proxies);
  const responseMat = calibrateResponse(cv, vec, timesMat);
  const response = new Float32Array(responseMat.data32F); // copy — heap growth detaches views
  vec.delete();
  freeAll(responseMat, timesMat, ...proxies.filter((m, i) => m !== frames[i]));

  const radiance = mergeRadianceLinear(
    frames.map((f) => samplesOf(cv, f)),
    to255Scale(cv, frames[0]),
    response,
    times,
  );
  const hdr = cv.matFromArray(frames[0].rows, frames[0].cols, cv.CV_32FC3, radiance);
  fillBlownHighlights(cv, hdr, frames);

  const tm = makeTonemap(cv, which);
  let ldr: Mat;
  if (tm) {
    ldr = new cv.Mat();
    tm.process(hdr, ldr);
    tm.delete?.();
  } else {
    ldr = tonemapPhotographic(cv, hdr);
  }
  hdr.delete();
  const out = to255(cv, ldr);
  ldr.delete();
  return out;
}

/** Merge an exposure bracket (16UC3 or 8UC3 RGB frames, any order). Returns a
 *  32FC3 hero Mat in 0..255 (caller deletes). Consumes `frames` only with
 *  `release`. */
export async function hdrMerge(
  cv: CV,
  frames: Mat[],
  opts: HdrOptions,
): Promise<Mat> {
  if (frames.length < 2) throw new Error(say("HDR merge needs at least 2 photos."));

  const order = exposureOrder(cv, frames, opts.exposureTimes);
  const sorted = order.map((k) => frames[k]);
  const times = order.map((k) => opts.exposureTimes?.[k] ?? NaN);

  let aligned: Mat[] | null = null;
  if (opts.align) {
    opts.onProgress?.(0.25, say("Aligning exposures…"));
    await tick();
    aligned = alignExposures(
      cv,
      sorted,
      (nWarn) => opts.onProgress?.(0.35, say("{count} frame(s) couldn't be aligned — used as shot", { count: nWarn })),
      opts.release,
    );
    if (opts.release) freeAll(...frames);
  }

  let working = aligned ?? sorted;
  let deghosted: Mat[] | null = null;
  const deghost = opts.deghost ?? "off";
  if (deghost !== "off") {
    opts.onProgress?.(0.4, say("Removing ghosts…"));
    await tick();
    deghosted = deghostFrames(cv, working, deghost);
    if (aligned || opts.release) freeAll(...working);
    aligned = null;
    working = deghosted;
  }

  const haveTimes = times.every((t) => isFinite(t) && t > 0);
  // Without a spread of exposures Debevec has nothing to calibrate against and
  // runs for minutes, so repeats of one exposure fuse instead.
  const canRadiance =
    opts.method === "radiance" &&
    haveTimes &&
    isExposureBracket(times) &&
    typeof cv.CalibrateDebevec === "function";

  opts.onProgress?.(0.5, canRadiance ? say("Recovering radiance…") : say("Fusing exposures…"));
  await tick();

  let result: Mat;
  try {
    result = canRadiance
      ? mergeRadiance(cv, working, times, opts.tonemap)
      : fuseExposures(cv, working);
  } finally {
    if (aligned) freeAll(...aligned);
    if (deghosted) freeAll(...deghosted);
    if (opts.release) freeAll(...frames);
  }

  opts.onProgress?.(0.9, say("Finishing…"));
  return result;
}
