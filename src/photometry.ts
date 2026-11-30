// Photometric alignment of a panorama row — the model the stitcher fits so
// every frame renders the scene the way the reference frame does before any
// pixel is blended. Parametric and colour-safe on purpose: a per-frame LUMA
// response (a quadratic in log-log space — exposure, gamma and a touch of
// shoulder/toe), a SHARED radial vignetting curve in source coordinates, and
// bounded per-frame channel gains for white-balance drift. Free-form per-value
// or per-channel curves fitted from overlaps looked more flexible but were
// biased (binning by a noisy value regresses every curve toward the mean, and
// the bias compounds along the chain) and could invent colour casts where the
// overlap held few samples; a handful of physically meaningful parameters can
// do neither.
//
// Pure typed arrays — no OpenCV — so the fit is exercised directly in Node.

export interface PhotoSample {
  /** Adjacent frame indices (i < j) observing the same scene point. */
  i: number;
  j: number;
  /** Encoded luma (0..255) recorded by each frame. */
  li: number;
  lj: number;
  /** Source-space radius of the observation in each frame, 0 centre … 1 corner. */
  ri: number;
  rj: number;
  /** Encoded RGB recorded by each frame. */
  ci: [number, number, number];
  cj: [number, number, number];
}

/** log(out/255) = a + b·u + c·u², u = log(in/255) − log(0.18) — maps a
 *  frame's encoded luma to the reference frame's rendition. Centred on
 *  mid-grey so the three terms stay near-orthogonal over a photographic
 *  tonal range (uncentred, slope and curvature trade off against the offset
 *  and the priors shrink the slope). */
export interface LumaCurve {
  a: number;
  b: number;
  c: number;
}

const X0 = Math.log(0.18);

/** Shared lens falloff, log V(r) = a·r² + b·r⁴ in the reference frame's
 *  encoded domain. A log-polynomial stays in the family under any power-law
 *  response, so one falloff serves frames of different gamma; two terms are
 *  what overlaps (the outer half of every frame) can pin while still
 *  extrapolating sanely into the interiors they never see. */
export interface Vignette {
  a: number;
  b: number;
}

export interface PhotometricModel {
  curves: LumaCurve[];
  vignette: Vignette;
  mid: number;
}

const IDENTITY_CURVE: LumaCurve = { a: X0, b: 1, c: 0 };
const HUBER_LOG = 0.1;
/** Past this log-residual a sample is content that differs (a moved subject,
 *  a misregistered edge), not a tone mismatch — dropped once the fit has
 *  settled enough to tell. */
const TRIM_LOG = 0.3;
const TRIM_AFTER = 3;
const ITERATIONS = 10;
/** Curvature is the parameter noise fits first; slope drifts next. Priors in
 *  per-pair-sample units keep both honest on thin overlaps while staying a
 *  few percent of what a normal overlap tells. */
const PRIOR_SLOPE = 0.02;
const PRIOR_CURVATURE = 0.2;
const PRIOR_VIGNETTE = 0.002;
const SLOPE_RANGE: [number, number] = [0.5, 2];
const CURVATURE_RANGE: [number, number] = [-0.5, 0.5];
/** The corner can never be darker than this fraction of the centre. */
const VIGNETTE_FLOOR = 0.25;
const CHANNEL_GAIN_RANGE: [number, number] = [0.8, 1.25];
/** A frame's white lifted by less than this (log, about one level) is fit
 *  noise, not exposure. */
const LIFT_TOLERANCE = 0.004;

const clampTo = (v: number, [lo, hi]: [number, number]): number => (v < lo ? lo : v > hi ? hi : v);

function evalCurve(c: LumaCurve, x: number): number {
  const u = x - X0;
  return c.a + c.b * u + c.c * u * u;
}

const LOG_FLOOR = Math.log(VIGNETTE_FLOOR);

function logV(v: Vignette, r: number): number {
  const r2 = r * r;
  return Math.max(LOG_FLOOR, v.a * r2 + v.b * r2 * r2);
}

/** Gaussian elimination with partial pivoting; `m` is n×(n+1) row-major. */
function solveDense(m: Float64Array, n: number): Float64Array | null {
  const w = n + 1;
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r * w + c]) > Math.abs(m[piv * w + c])) piv = r;
    if (Math.abs(m[piv * w + c]) < 1e-12) return null;
    if (piv !== c)
      for (let k = 0; k < w; k++) {
        const t = m[c * w + k];
        m[c * w + k] = m[piv * w + k];
        m[piv * w + k] = t;
      }
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r * w + c] / m[c * w + c];
      if (f === 0) continue;
      for (let k = c; k < w; k++) m[r * w + k] -= f * m[c * w + k];
    }
  }
  const x = new Float64Array(n);
  for (let r = 0; r < n; r++) x[r] = m[r * w + n] / m[r * w + r];
  return x;
}

/** Fit the per-frame luma curves (reference pinned to identity) and the shared
 *  vignetting to the overlap samples, as a total-least-squares fit solved by
 *  Gauss–Newton; the passes also re-weight — Huber against noise and, once
 *  the fit has settled, gross outliers (moving subjects, misregistered
 *  edges) dropped. `initGain` seeds each frame's exposure (the scalar
 *  estimator's gamma-space multipliers). `exifGain`, the same multipliers
 *  from the camera's exposure record, seeds it instead when every frame has
 *  one: an overlap's median is the content it happens to hold (a trunk near
 *  the lens, swung through by parallax, can fill most of it), while the
 *  record is what the camera did. Outliers are then judged against what the
 *  camera did, and clean overlaps still move the fit wherever they agree
 *  (a develop edit the record can't show). */
export function fitPhotometry(
  samples: PhotoSample[],
  n: number,
  mid: number,
  initGain: number[],
  exifGain?: (number | null)[],
): PhotometricModel {
  const seed = exifGain && exifGain.length === n && exifGain.every((g) => g != null && g > 0) ? (exifGain as number[]) : initGain;
  const curves: LumaCurve[] = Array.from({ length: n }, (_, i) => ({
    a: X0 + (i === mid ? 0 : Math.log(Math.max(1e-3, seed[i] ?? 1))),
    b: 1,
    c: 0,
  }));
  const vig: Vignette = { a: 0, b: 0 };
  const usable = samples.filter((s) => s.li >= 4 && s.lj >= 4 && s.li <= 252 && s.lj <= 252);
  if (usable.length < 32 || n < 2) return { curves, vignette: vig, mid };

  // Centred log lumas: the curve's own coordinate.
  const xs = usable.map((s) => Math.log(s.li / 255) - X0);
  const ys = usable.map((s) => Math.log(s.lj / 255) - X0);
  const perPair = usable.length / Math.max(1, n - 1);
  const free = (i: number): number => (i < mid ? i : i - 1); // parameter block of frame i
  const m = 3 * (n - 1); // curve coefficients, then the two falloff terms
  const dim = m + 2;
  const W = dim + 1;

  const curveAt = (c: LumaCurve, u: number): number => c.a + c.b * u + c.c * u * u;
  const residual = (k: number): number => {
    const s = usable[k];
    return curveAt(curves[s.i], xs[k]) - logV(vig, s.ri) - (curveAt(curves[s.j], ys[k]) - logV(vig, s.rj));
  };
  const weight = (e: number, trim: boolean): number => {
    const ae = Math.abs(e);
    if (trim && ae > TRIM_LOG) return 0;
    return ae > HUBER_LOG ? HUBER_LOG / ae : 1;
  };

  // Both lumas of a sample are noisy: a match never lands on quite the same
  // scene point (swaying leaves, parallax). Least squares on the plain
  // difference e = f_i(x) − f_j(y) then rewards flattening every curve away
  // from the reference (flatter curves, smaller differences), and the
  // attenuation compounds frame by frame along the row. So each residual is
  // measured in the slopes it was mapped through, s = √((f_i′² + f_j′²)/2):
  // a total-least-squares fit, solved by Gauss–Newton since s moves with the
  // slopes too.
  const theta = new Float64Array(dim);
  const row: { k: number; v: number }[] = [];
  for (let iter = 0; iter < ITERATIONS; iter++) {
    const trim = iter >= TRIM_AFTER;
    const N = new Float64Array(dim * W);
    for (let i = 0; i < n; i++) if (i !== mid) theta.set([curves[i].a, curves[i].b, curves[i].c], free(i) * 3);
    theta[m] = vig.a;
    theta[m + 1] = vig.b;
    for (let k = 0; k < usable.length; k++) {
      const s = usable[k];
      const x = xs[k];
      const y = ys[k];
      const di = curves[s.i].b + 2 * curves[s.i].c * x;
      const dj = curves[s.j].b + 2 * curves[s.j].c * y;
      const scale = Math.sqrt(0.5 * (di * di + dj * dj));
      const e = residual(k);
      const r = e / scale;
      const w = weight(r, trim);
      if (w === 0) continue;
      // ∂r/∂θ = (∂e/∂θ)/s − (e/s²)·∂s/∂θ, with ∂s/∂b = f′/(2s), ∂s/∂c = f′·u/s.
      const q = e / (2 * scale * scale * scale);
      row.length = 0;
      if (s.i !== mid) {
        const o = free(s.i) * 3;
        row.push({ k: o, v: 1 / scale }, { k: o + 1, v: x / scale - q * di }, { k: o + 2, v: (x * x) / scale - 2 * q * di * x });
      }
      if (s.j !== mid) {
        const o = free(s.j) * 3;
        row.push({ k: o, v: -1 / scale }, { k: o + 1, v: -y / scale - q * dj }, { k: o + 2, v: -(y * y) / scale - 2 * q * dj * y });
      }
      const ri2 = s.ri * s.ri;
      const rj2 = s.rj * s.rj;
      row.push({ k: m, v: (rj2 - ri2) / scale }, { k: m + 1, v: (rj2 * rj2 - ri2 * ri2) / scale });
      // Linearized: r(θ) ≈ r + J·(θ − θ₀) = J·θ + (r − J·θ₀).
      let cst = r;
      for (const a of row) cst -= a.v * theta[a.k];
      for (const a of row) {
        N[a.k * W + dim] -= w * a.v * cst;
        for (const b of row) N[a.k * W + b.k] += w * a.v * b.v;
      }
    }
    for (let i = 0; i < n; i++) {
      if (i === mid) continue;
      const kb = free(i) * 3 + 1;
      const kc = free(i) * 3 + 2;
      N[kb * W + kb] += PRIOR_SLOPE * perPair;
      N[kb * W + dim] += PRIOR_SLOPE * perPair; // toward b = 1
      N[kc * W + kc] += PRIOR_CURVATURE * perPair; // toward c = 0
    }
    for (let k = m; k < dim; k++) N[k * W + k] += PRIOR_VIGNETTE * usable.length; // toward no falloff

    const sol = solveDense(N, dim);
    if (!sol) break;
    for (let i = 0; i < n; i++) {
      if (i === mid) continue;
      const o = free(i) * 3;
      curves[i] = {
        a: sol[o],
        b: clampTo(sol[o + 1], SLOPE_RANGE),
        c: clampTo(sol[o + 2], CURVATURE_RANGE),
      };
    }
    vig.a = sol[m];
    vig.b = sol[m + 1];
    const corner = vig.a + vig.b;
    if (corner < LOG_FLOOR) {
      const s = LOG_FLOOR / corner;
      vig.a *= s;
      vig.b *= s;
    }
  }
  return { curves, vignette: vig, mid };
}

/** The fit renders every frame the way the reference frame does. When the
 *  reference had more exposure than a frame (auto ISO on a row from a dark
 *  forest to a bright valley), that lifts the frame, and its sky goes past
 *  white. Moves the whole row down together, by one shared offset, until no
 *  frame's white is lifted: the frames agree as before and nothing a frame
 *  recorded is clipped. Lens falloff is left out: lifting corners is what
 *  removing it means. */
export function holdHighlights(model: PhotometricModel): PhotometricModel {
  const white = -X0; // log(255/255) in the curves' centred coordinate
  const lift = Math.max(0, ...model.curves.map((c) => c.a + c.b * white + c.c * white * white));
  if (lift < LIFT_TOLERANCE) return model;
  return { ...model, curves: model.curves.map((c) => ({ ...c, a: c.a - lift })) };
}

/** Multiplier that removes the fitted falloff at source radius `r`. */
export function vignetteFactor(v: Vignette, r: number): number {
  return Math.exp(-logV(v, r));
}

/** Frame luma → reference luma, tabulated for 8-bit input (monotone; 0 stays
 *  0 so out-of-coverage black never lifts). Values may exceed 255: a frame
 *  darker than the reference keeps its highlight headroom in float. */
export function lumaTable(curve: LumaCurve): Float32Array {
  const t = new Float32Array(256);
  for (let v = 1; v < 256; v++) {
    const mapped = 255 * Math.exp(evalCurve(curve, Math.log(v / 255)));
    t[v] = Math.max(t[v - 1], mapped);
  }
  return t;
}

function lookup(t: Float32Array, l: number): number {
  const c = l <= 0 ? 0 : l >= 255 ? 255 : l;
  const k = Math.floor(c);
  const f = c - k;
  return k >= 255 ? t[255] : t[k] * (1 - f) + t[k + 1] * f;
}

const REC601 = [0.299, 0.587, 0.114] as const;

/** Per-frame per-channel gains that bring each frame's colour balance to the
 *  reference's (auto white balance drifts across a sweep): overlap medians of
 *  the luma-corrected channel ratios, chained to the reference and bounded. */
export function fitChannelGains(
  samples: PhotoSample[],
  model: PhotometricModel,
  n: number,
  mid: number,
): number[][] {
  const tables = model.curves.map(lumaTable);
  const corrected = (frame: number, c: readonly number[], l: number, r: number): number[] => {
    const f = l > 0.5 ? (lookup(tables[frame], l) / l) * vignetteFactor(model.vignette, r) : 1;
    return [c[0] * f, c[1] * f, c[2] * f];
  };
  const pairGain = (to: number, from: number): number[] => {
    const ratios: number[][] = [[], [], []];
    for (const s of samples) {
      if (!((s.i === to && s.j === from) || (s.i === from && s.j === to))) continue;
      const a = s.i === to ? corrected(to, s.ci, s.li, s.ri) : corrected(to, s.cj, s.lj, s.rj);
      const b = s.i === from ? corrected(from, s.ci, s.li, s.ri) : corrected(from, s.cj, s.lj, s.rj);
      for (let ch = 0; ch < 3; ch++)
        if (a[ch] >= 8 && a[ch] <= 248 && b[ch] >= 8 && b[ch] <= 248) ratios[ch].push(a[ch] / b[ch]);
    }
    return ratios.map((rs) => {
      if (rs.length < 64) return 1;
      rs.sort((x, y) => x - y);
      return clampTo(rs[rs.length >> 1], CHANNEL_GAIN_RANGE);
    });
  };
  const gains: number[][] = new Array(n);
  gains[mid] = [1, 1, 1];
  for (let i = mid + 1; i < n; i++) gains[i] = pairGain(i - 1, i).map((g, ch) => g * gains[i - 1][ch]);
  for (let i = mid - 1; i >= 0; i--) gains[i] = pairGain(i + 1, i).map((g, ch) => g * gains[i + 1][ch]);
  return gains;
}

/** Baked per-frame correction: luma table, channel gains, shared vignetting. */
export interface FrameCorrection {
  table: Float32Array;
  gain: number[];
  vignette: Vignette;
}

export function frameCorrections(model: PhotometricModel, gains: number[][]): FrameCorrection[] {
  return model.curves.map((c, i) => ({ table: lumaTable(c), gain: gains[i], vignette: model.vignette }));
}

/** Correct interleaved RGB pixels to the reference rendition, on the 0..255
 *  scale (`scale` brings the samples there: 1/257 for 16-bit). `radius` holds
 *  each pixel's source-space radius (0 = not sampled from the frame).
 *  Hue-preserving: every channel scales by the same luma ratio × falloff, then
 *  its own bounded gain. The luma table interpolates between its 8-bit
 *  entries, so 16-bit samples keep their levels. Float output keeps highlight
 *  headroom. */
export function correctPixels(
  rgb: ArrayLike<number>,
  radius: Float32Array | null,
  fc: FrameCorrection,
  scale = 1,
): Float32Array {
  const out = new Float32Array(rgb.length);
  const px = rgb.length / 3;
  for (let p = 0; p < px; p++) {
    const r = rgb[p * 3] * scale;
    const g = rgb[p * 3 + 1] * scale;
    const b = rgb[p * 3 + 2] * scale;
    const l = REC601[0] * r + REC601[1] * g + REC601[2] * b;
    let f = 1;
    if (l > 0.5) {
      f = lookup(fc.table, l) / l;
      if (radius) f *= vignetteFactor(fc.vignette, radius[p]);
    }
    out[p * 3] = r * f * fc.gain[0];
    out[p * 3 + 1] = g * f * fc.gain[1];
    out[p * 3 + 2] = b * f * fc.gain[2];
  }
  return out;
}

/** Overlap samples from low-res canvas warps of a row: for each adjacent
 *  pair, every `stride`-th pixel both frames cover with usable values. */
export function collectSamples(
  warps: Uint8Array[],
  coverage: Uint8Array[],
  radius: Float32Array[],
  stride = 2,
): PhotoSample[] {
  const out: PhotoSample[] = [];
  const px = coverage[0].length;
  for (let i = 0; i + 1 < warps.length; i++) {
    const a = warps[i];
    const b = warps[i + 1];
    for (let p = 0; p < px; p += stride) {
      if (coverage[i][p] <= 128 || coverage[i + 1][p] <= 128) continue;
      const ci: [number, number, number] = [a[p * 3], a[p * 3 + 1], a[p * 3 + 2]];
      const cj: [number, number, number] = [b[p * 3], b[p * 3 + 1], b[p * 3 + 2]];
      const li = REC601[0] * ci[0] + REC601[1] * ci[1] + REC601[2] * ci[2];
      const lj = REC601[0] * cj[0] + REC601[1] * cj[1] + REC601[2] * cj[2];
      if (li < 4 || li > 252 || lj < 4 || lj > 252) continue;
      out.push({ i, j: i + 1, li, lj, ri: radius[i][p], rj: radius[i + 1][p], ci, cj });
    }
  }
  return out;
}

export { IDENTITY_CURVE };
