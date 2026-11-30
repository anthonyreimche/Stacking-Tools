// Rotation-model registration — the geometry real stitchers optimize.
//
// A panning camera is a fixed centre of projection with a per-frame ROTATION:
// pixel p in frame i corresponds to the world ray R_i·K⁻¹·p̂. Pairwise 2D
// transforms chained along an unwrapped cylinder (the previous model) can't
// express pitch/roll and accumulate drift — the classic symptoms are skies that
// double while the ground aligns. Here the pairwise matches feed a small
// Levenberg–Marquardt BUNDLE ADJUSTMENT over every frame's rotation plus the
// shared focal, exactly like OpenCV's stitching module (BundleAdjusterRay) and
// commercial stitchers. Wave correction then levels the camera track.
//
// Conventions: row-major 3×3 matrices; camera x right, y DOWN, z forward;
// R_i maps camera-i coordinates to world coordinates; K = diag(f, f, 1) in
// principal-point-centred pixels. Everything is plain numbers — no cv — so the
// Node suite exercises it directly.

export type Vec3 = [number, number, number];
export type Mat3 = number[]; // length 9, row-major

export const M3_I: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function m3Mul(a: Mat3, b: Mat3): Mat3 {
  const o = new Array(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}

export function m3T(a: Mat3): Mat3 {
  return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
}

export function m3V(a: Mat3, v: Vec3): Vec3 {
  return [
    a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
    a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
    a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
  ];
}

/** Rodrigues exponential map: angle-axis vector → rotation matrix. */
export function expSO3(r: Vec3): Mat3 {
  const th = Math.hypot(r[0], r[1], r[2]);
  if (th < 1e-12) return [...M3_I];
  const kx = r[0] / th;
  const ky = r[1] / th;
  const kz = r[2] / th;
  const c = Math.cos(th);
  const s = Math.sin(th);
  const t = 1 - c;
  return [
    t * kx * kx + c, t * kx * ky - s * kz, t * kx * kz + s * ky,
    t * kx * ky + s * kz, t * ky * ky + c, t * ky * kz - s * kx,
    t * kx * kz - s * ky, t * ky * kz + s * kx, t * kz * kz + c,
  ];
}

/** Rodrigues logarithm: rotation matrix → angle-axis vector. */
export function logSO3(R: Mat3): Vec3 {
  const tr = R[0] + R[4] + R[8];
  const cos = Math.min(1, Math.max(-1, (tr - 1) / 2));
  const th = Math.acos(cos);
  if (th < 1e-9) return [0, 0, 0];
  const s = 2 * Math.sin(th);
  return [
    ((R[7] - R[5]) / s) * th,
    ((R[2] - R[6]) / s) * th,
    ((R[3] - R[1]) / s) * th,
  ];
}

/** Nearest rotation to an arbitrary 3×3 (Gram-Schmidt on rows + det fix) —
 *  cleans the scale/shear a homography-derived estimate carries. */
export function so3Orthonormalize(M: Mat3): Mat3 {
  let r0: Vec3 = [M[0], M[1], M[2]];
  const n0 = Math.hypot(...r0) || 1;
  r0 = [r0[0] / n0, r0[1] / n0, r0[2] / n0];
  let r1: Vec3 = [M[3], M[4], M[5]];
  const d01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
  r1 = [r1[0] - d01 * r0[0], r1[1] - d01 * r0[1], r1[2] - d01 * r0[2]];
  const n1 = Math.hypot(...r1) || 1;
  r1 = [r1[0] / n1, r1[1] / n1, r1[2] / n1];
  const r2: Vec3 = [
    r0[1] * r1[2] - r0[2] * r1[1],
    r0[2] * r1[0] - r0[0] * r1[2],
    r0[0] * r1[1] - r0[1] * r1[0],
  ];
  return [...r0, ...r1, ...r2];
}

/** Relative rotation R_ab (camera-b ray → camera-a ray) from a CENTRED
 *  homography mapping b px → a px, given the shared focal: M = K⁻¹·H·K,
 *  scale-normalized and projected onto SO(3). */
export function rotationFromHomography(Hc: Mat3, f: number): Mat3 {
  const M: Mat3 = [
    Hc[0], Hc[1], Hc[2] / f,
    Hc[3], Hc[4], Hc[5] / f,
    Hc[6] * f, Hc[7] * f, Hc[8],
  ];
  const det =
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6]);
  const s = det > 1e-12 ? Math.pow(det, -1 / 3) : 1;
  return so3Orthonormalize(M.map((v) => v * s));
}

// ── Radial distortion ────────────────────────────────────────────────────────
// One shared lens: xd = xu·(1 + k1·r² + k2·r⁴) in NORMALIZED coords (px / f).
// The projection side applies the model forward; observed pixels invert it with
// a few fixed-point iterations (standard, converges fast for photographic k).

/** Forward: normalized undistorted → distorted. */
export function distortNorm(xu: number, yu: number, k1: number, k2: number): { x: number; y: number } {
  const r2 = xu * xu + yu * yu;
  const d = 1 + k1 * r2 + k2 * r2 * r2;
  return { x: xu * d, y: yu * d };
}

/** Inverse: normalized distorted → undistorted (fixed-point; extra iterations
 *  cover the slow contraction at wide-angle corner radii). */
export function undistortNorm(xd: number, yd: number, k1: number, k2: number): { x: number; y: number } {
  let xu = xd;
  let yu = yd;
  for (let i = 0; i < 10; i++) {
    const r2 = xu * xu + yu * yu;
    const d = 1 + k1 * r2 + k2 * r2 * r2;
    if (d < 0.2) break; // absurd parameters mid-optimization — stop iterating
    xu = xd / d;
    yu = yd / d;
  }
  return { x: xu, y: yu };
}

/** Slowest the distorted radius may grow with the undistorted one inside a
 *  frame: below it the warp stretches a sliver of the capture across the
 *  canvas (a radial smear), and at zero the model folds back on itself. */
const MIN_LENS_SLOPE = 0.25;

/** Smallest undistorted radius where the model's slope d(r·(1 + k1r² + k2r⁴))/dr
 *  falls to `slope`, or Infinity if it never does. */
function radiusAtSlope(k1: number, k2: number, slope: number): number {
  // 1 + 3k1·s + 5k2·s² = slope, with s = r².
  const a = 5 * k2;
  const b = 3 * k1;
  const c = 1 - slope;
  let s = Infinity;
  if (Math.abs(a) < 1e-12) {
    if (b < 0) s = -c / b;
  } else {
    const disc = b * b - 4 * a * c;
    if (disc >= 0) {
      const q = Math.sqrt(disc);
      for (const root of [(-b - q) / (2 * a), (-b + q) / (2 * a)]) if (root > 0 && root < s) s = root;
    }
  }
  return Math.sqrt(s);
}

/** Undistorted radius where the lens model turns back on itself (Infinity
 *  for a model that keeps increasing). Rays past it have no capture. */
export function lensFoldRadius(k1: number, k2: number): number {
  return radiusAtSlope(k1, k2, 0);
}

/** Whether the model maps out to distorted radius `rd` (normalized) one-to-one,
 *  growing at least MIN_LENS_SLOPE all the way: true when every pixel of a
 *  frame whose corner is at `rd` has a well-defined, unsmeared ray. */
export function lensReaches(k1: number, k2: number, rd: number): boolean {
  return lensShortfall(k1, k2, rd) === 0;
}

/** How far short of distorted radius `rd` the model's one-to-one range ends
 *  (0 when it reaches). Continuous in k1, k2, so the solve can be steered. */
function lensShortfall(k1: number, k2: number, rd: number): number {
  const r = radiusAtSlope(k1, k2, MIN_LENS_SLOPE);
  if (!isFinite(r)) return 0;
  return Math.max(0, rd - r * (1 + k1 * r * r + k2 * r ** 4));
}

// ── Bundle adjustment ────────────────────────────────────────────────────────

/** Matched points between two frames, in principal-point-CENTRED pixels. */
export interface BAPair {
  i: number;
  j: number;
  pts: { xi: number; yi: number; xj: number; yj: number }[];
}

export interface BAResult {
  /** Per-frame camera→world rotations (world = frame 0's camera). */
  R: Mat3[];
  /** Shared focal, same pixel units as the match coordinates. */
  f: number;
  /** Shared radial distortion (normalized coords): xd = xu(1 + k1r² + k2r⁴). */
  k1: number;
  k2: number;
  /** Root-mean-square reprojection error over Huber-weighted inliers (px). */
  rmse: number;
}

const HUBER_PX = 4;
/** Prior width of the lens-reach penalty: falling 0.01 focal lengths short of
 *  the frame corner costs as much as the matches misfitting by 1 px rms. */
const LENS_REACH_WIDTH = 0.01;
const K_MAX = 0.8;

/** Solve small dense SPD system (A + λ·diag(A))·x = b via Cholesky. */
function solveDamped(A: Float64Array, b: Float64Array, m: number, lambda: number): Float64Array | null {
  const L = new Float64Array(m * m);
  for (let r = 0; r < m; r++)
    for (let c = 0; c <= r; c++) {
      let sum = A[r * m + c] + (r === c ? lambda * Math.max(A[r * m + r], 1e-9) : 0);
      for (let k = 0; k < c; k++) sum -= L[r * m + k] * L[c * m + k];
      if (r === c) {
        if (sum <= 0) return null;
        L[r * m + r] = Math.sqrt(sum);
      } else {
        L[r * m + c] = sum / L[c * m + c];
      }
    }
  const y = new Float64Array(m);
  for (let r = 0; r < m; r++) {
    let sum = b[r];
    for (let k = 0; k < r; k++) sum -= L[r * m + k] * y[k];
    y[r] = sum / L[r * m + r];
  }
  const x = new Float64Array(m);
  for (let r = m - 1; r >= 0; r--) {
    let sum = y[r];
    for (let k = r + 1; k < m; k++) sum -= L[k * m + r] * x[k];
    x[r] = sum / L[r * m + r];
  }
  return x;
}

/** Soft constraints on the intrinsics, as widths: a deviation of one width
 *  costs as much as the whole match set misfitting by 1 px rms. Focal is
 *  relative (0.05 = 5% of `fInit`); k1/k2 are absolute. Matches rarely cover
 *  a frame evenly — a landscape has none in the sky — and on such data the
 *  focal and the r⁴ distortion term are nearly interchangeable: a 25% focal
 *  error with a large k2 fits the ground as well as the truth and splits the
 *  sky. The priors keep the solve on the physical side; well-spread matches
 *  still move it wherever they need. */
export interface BAPriors {
  focal: number;
  k1: number;
  k2: number;
  /** Farthest frame pixel from the centre (match units). Matches stop short
   *  of the corners, and a model fitted to them can fold before it gets
   *  there; the solve keeps the lens one-to-one out to this radius. */
  frameRadius?: number;
}

/** Bundle-adjust per-frame rotations, the shared focal and the shared radial
 *  distortion from pairwise matches. `rInit` are absolute rotations (frame 0 =
 *  identity stays fixed); Huber weighting keeps outliers from steering. Pure
 *  Levenberg–Marquardt with numeric Jacobians — the problem is tiny. */
export function bundleAdjust(
  pairs: BAPair[],
  rInit: Mat3[],
  fInit: number,
  priors?: BAPriors,
): BAResult {
  const n = rInit.length;
  const m = 3 + 3 * (n - 1);
  const nData = pairs.reduce((s, p) => s + p.pts.length, 0) * 2;
  const nRes = nData + (priors ? 3 : 0) + (priors?.frameRadius ? 1 : 0);
  const priorWeight = (width: number): number => Math.sqrt(nData) / width;

  // Parameter vector: [f, k1, k2, rodrigues_1 … rodrigues_{n-1}].
  const p0 = new Float64Array(m);
  p0[0] = fInit;
  for (let i = 1; i < n; i++) p0.set(logSO3(rInit[i]), 3 + 3 * (i - 1));

  const rotsOf = (p: Float64Array): Mat3[] => {
    const R: Mat3[] = [[...M3_I]];
    for (let i = 1; i < n; i++) {
      const o = 3 + 3 * (i - 1);
      R.push(expSO3([p[o], p[o + 1], p[o + 2]]));
    }
    return R;
  };

  const residuals = (p: Float64Array, out: Float64Array): void => {
    const f = p[0];
    const k1 = p[1];
    const k2 = p[2];
    const R = rotsOf(p);
    const RT = R.map(m3T);
    let k = 0;
    for (const pair of pairs) {
      const Rji = m3Mul(RT[pair.i], R[pair.j]); // cam_j ray → cam_i ray
      for (const pt of pair.pts) {
        const u = undistortNorm(pt.xj / f, pt.yj / f, k1, k2);
        const ray: Vec3 = [u.x, u.y, 1];
        const c = m3V(Rji, ray);
        if (c[2] < 1e-6) {
          out[k++] = 1e3;
          out[k++] = 1e3;
          continue;
        }
        const d = distortNorm(c[0] / c[2], c[1] / c[2], k1, k2);
        let ex = f * d.x - pt.xi;
        let ey = f * d.y - pt.yi;
        const e = Math.hypot(ex, ey);
        if (e > HUBER_PX) {
          const w = Math.sqrt(HUBER_PX / e);
          ex *= w;
          ey *= w;
        }
        out[k++] = ex;
        out[k++] = ey;
      }
    }
    if (priors) {
      out[k++] = priorWeight(priors.focal) * Math.log(f / fInit);
      out[k++] = priorWeight(priors.k1) * k1;
      out[k++] = priorWeight(priors.k2) * k2;
      if (priors.frameRadius)
        out[k++] = priorWeight(LENS_REACH_WIDTH) * lensShortfall(k1, k2, priors.frameRadius / f);
    }
  };

  const r = new Float64Array(nRes);
  const rTmp = new Float64Array(nRes);
  const J = new Float64Array(nRes * m);
  let p = Float64Array.from(p0);
  residuals(p, r);
  let cost = r.reduce((s, v) => s + v * v, 0);

  // The focal and the distortion terms trade off against each other; released
  // together from k=0 they descend into a joint local valley. Solve in stages
  // — rotations+focal first, then rotations+focal+k1, then everything — the
  // progressive activation SfM pipelines use.
  const lmRun = (nFrozen: number, maxIter: number): void => {
    let lambda = 1e-3;
    // One tiny accepted step is NOT convergence — it may just be a cautious
    // move under a temporarily large λ. Stop only after sustained stagnation.
    let smallSteps = 0;
    const frozen = (c: number): boolean => c >= 1 && c <= nFrozen;
    for (let iter = 0; iter < maxIter; iter++) {
      // Numeric Jacobian (central differences).
      for (let c = 0; c < m; c++) {
        if (frozen(c)) {
          for (let row = 0; row < nRes; row++) J[row * m + c] = 0;
          continue;
        }
        const eps = c === 0 ? Math.max(1e-3 * p[0], 0.05) : c <= 2 ? 1e-4 : 1e-5;
        const save = p[c];
        p[c] = save + eps;
        residuals(p, rTmp);
        for (let row = 0; row < nRes; row++) J[row * m + c] = rTmp[row];
        p[c] = save - eps;
        residuals(p, rTmp);
        for (let row = 0; row < nRes; row++)
          J[row * m + c] = (J[row * m + c] - rTmp[row]) / (2 * eps);
        p[c] = save;
      }
      // Normal equations.
      const A = new Float64Array(m * m);
      const g = new Float64Array(m);
      for (let row = 0; row < nRes; row++) {
        const ro = row * m;
        for (let a = 0; a < m; a++) {
          const Ja = J[ro + a];
          if (Ja === 0) continue;
          g[a] -= Ja * r[row];
          for (let b = a; b < m; b++) A[a * m + b] += Ja * J[ro + b];
        }
      }
      for (let a = 0; a < m; a++) for (let b = 0; b < a; b++) A[a * m + b] = A[b * m + a];
      for (let c = 1; c <= nFrozen; c++) A[c * m + c] = 1; // pinned: δ = 0

      // Escalate λ until a step is accepted or the trust region is exhausted —
      // a FIXED attempt count starting from a tiny post-accept λ can fail to
      // reach the region where a damped step works, stalling far from optimum.
      let improved = false;
      while (lambda <= 1e8) {
        const delta = solveDamped(A, g, m, lambda);
        if (delta) {
          const cand = Float64Array.from(p);
          for (let c = 0; c < m; c++) cand[c] += frozen(c) ? 0 : delta[c];
          if (
            cand[0] > 0.1 * fInit && cand[0] < 10 * fInit &&
            Math.abs(cand[1]) < K_MAX && Math.abs(cand[2]) < K_MAX
          ) {
            residuals(cand, rTmp);
            const cCost = rTmp.reduce((s, v) => s + v * v, 0);
            if (isFinite(cCost) && cCost < cost) {
              p = cand;
              r.set(rTmp);
              const rel = (cost - cCost) / Math.max(cost, 1e-12);
              cost = cCost;
              lambda = Math.max(lambda / 3, 1e-8);
              improved = true;
              smallSteps = rel < 1e-7 ? smallSteps + 1 : 0;
              if (smallSteps >= 4) iter = maxIter;
              break;
            }
          }
        }
        lambda *= 10;
      }
      if (!improved) break;
    }
  };

  lmRun(2, 60); // rotations + focal (k1, k2 pinned at 0)
  lmRun(1, 40); // release k1
  lmRun(0, 60); // release k2

  let dataCost = 0;
  for (let k = 0; k < nData; k++) dataCost += r[k] * r[k];
  return {
    R: rotsOf(p),
    f: p[0],
    k1: p[1],
    k2: p[2],
    rmse: Math.sqrt(dataCost / Math.max(1, nData)),
  };
}

// ── Wave correction ──────────────────────────────────────────────────────────

/** Eigenvalues of a symmetric 3×3, ascending, with their unit eigenvectors
 *  (Jacobi sweeps). */
function symmetricEigen(A: Mat3): { values: number[]; vectors: Vec3[] } {
  const a = [...A];
  let V: Mat3 = [...M3_I];
  for (let sweep = 0; sweep < 24; sweep++) {
    // Largest off-diagonal element.
    let p = 0;
    let q = 1;
    let mx = Math.abs(a[1]);
    if (Math.abs(a[2]) > mx) {
      mx = Math.abs(a[2]);
      p = 0;
      q = 2;
    }
    if (Math.abs(a[5]) > mx) {
      mx = Math.abs(a[5]);
      p = 1;
      q = 2;
    }
    if (mx < 1e-12) break;
    const app = a[p * 3 + p];
    const aqq = a[q * 3 + q];
    const apq = a[p * 3 + q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    const G: Mat3 = [...M3_I];
    G[p * 3 + p] = c;
    G[q * 3 + q] = c;
    G[p * 3 + q] = s;
    G[q * 3 + p] = -s;
    const GT = m3T(G);
    const next = m3Mul(GT, m3Mul(a, G));
    a.splice(0, 9, ...next);
    V = m3Mul(V, G);
  }
  const order = [0, 1, 2].sort((i, j) => a[i * 4] - a[j * 4]);
  return {
    values: order.map((i) => a[i * 4]),
    vectors: order.map((i): Vec3 => [V[i], V[3 + i], V[6 + i]]),
  };
}

/** Rotation taking unit vector `from` to unit vector `to`. */
function rotationBetween(from: Vec3, to: Vec3): Mat3 {
  const cross: Vec3 = [
    from[1] * to[2] - from[2] * to[1],
    from[2] * to[0] - from[0] * to[2],
    from[0] * to[1] - from[1] * to[0],
  ];
  const s = Math.hypot(...cross);
  const c = Math.min(1, Math.max(-1, from[0] * to[0] + from[1] * to[1] + from[2] * to[2]));
  if (s < 1e-12) return c > 0 ? [...M3_I] : expSO3([Math.PI, 0, 0]);
  const angle = Math.atan2(s, c);
  return expSO3([(cross[0] / s) * angle, (cross[1] / s) * angle, (cross[2] / s) * angle]);
}

/** Narrowest pan whose x-axes still trace the horizontal plane. */
const MIN_SWEEP = (3 * Math.PI) / 180;
/** Per-frame spread of x-axes across a MIN_SWEEP pan: the variance of a
 *  uniform spread of angles, θ²/12. */
const MIN_SWEEP_SPREAD = (MIN_SWEEP * MIN_SWEEP) / 12;
/** How far the sweep's spread must stand above the spread out of its plane
 *  (roll and tilt jitter) to be read as the horizon. */
const SWEEP_OVER_JITTER = 4;

/** Wave correction (horizon levelling): the camera x-axes of a panned row all
 *  lie in the horizontal plane, so the global "up" is the direction most
 *  orthogonal to every x-axis — the smallest eigenvector of Σ xᵢxᵢᵀ. Returns
 *  rotations re-expressed with that up mapped to +y (y is down, sign chosen to
 *  keep the scene upright).
 *
 *  Frames that hardly pan (one view shot several times, or an upright
 *  panorama tilted rather than panned) leave every x-axis pointing one way:
 *  the plane is then noise, and its "up" can be the viewing direction, which
 *  turns the cameras to face along the cylinder. Such frames keep the
 *  reference frame's up, only levelled about the shared x-axis. */
export function waveCorrect(Rs: Mat3[]): Mat3[] {
  const A: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const R of Rs) {
    const x: Vec3 = [R[0], R[3], R[6]]; // world coords of camera x-axis
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++) A[r * 3 + c] += x[r] * x[c];
  }
  const { values, vectors } = symmetricEigen(A);
  const swept = values[1] >= MIN_SWEEP_SPREAD * Rs.length && values[1] >= SWEEP_OVER_JITTER * values[0];
  let up = swept ? vectors[0] : levelledUp(vectors[2]);
  // +y is down in camera coords; keep "up" agreeing with the average frame.
  let ySum = 0;
  for (const R of Rs) ySum += R[1] * up[0] + R[4] * up[1] + R[7] * up[2];
  if (ySum < 0) up = [-up[0], -up[1], -up[2]];
  const W = rotationBetween(up, [0, 1, 0]);
  return Rs.map((R) => so3Orthonormalize(m3Mul(W, R)));
}

/** The world's +y (the reference frame's own up, as shot) with its component
 *  along `xAxis` removed: the up that levels the shared x-axis and keeps
 *  every frame's tilt. */
function levelledUp(xAxis: Vec3): Vec3 {
  const up: Vec3 = [-xAxis[1] * xAxis[0], 1 - xAxis[1] * xAxis[1], -xAxis[1] * xAxis[2]];
  const len = Math.hypot(...up);
  return [up[0] / len, up[1] / len, up[2] / len];
}

/** Yaw of a camera's forward axis in the world (radians, atan2(x, z)). */
export function yawOf(R: Mat3): number {
  return Math.atan2(R[2], R[8]);
}

/** Re-express all rotations so `center`'s yaw becomes 0 (canvas centring). */
export function centerYaw(Rs: Mat3[], center: number): Mat3[] {
  const y = yawOf(Rs[center]);
  const W = expSO3([0, -y, 0]);
  return Rs.map((R) => m3Mul(W, R));
}

/** A row tilted up or down (floor to ceiling, rocks to sky) runs along the
 *  cylinder's axis, where the canvas keeps only the band every frame shares
 *  and bends the horizon. When the frames sweep further up and down than
 *  across, re-express them a quarter turn about the viewing axis (world
 *  down becomes right) so the sweep runs across; `quarterTurn` says the
 *  stitched canvas must turn a quarter clockwise to stand upright. */
export function sweepAcross(Rs: Mat3[]): { Rs: Mat3[]; quarterTurn: boolean } {
  const across = Rs.map((R) => Math.atan2(R[2], R[8]));
  const upDown = Rs.map((R) => Math.asin(Math.max(-1, Math.min(1, R[5]))));
  const spread = (a: number[]): number => Math.max(...a) - Math.min(...a);
  if (spread(upDown) <= spread(across)) return { Rs, quarterTurn: false };
  const W = expSO3([0, 0, -Math.PI / 2]);
  return { Rs: Rs.map((R) => m3Mul(W, R)), quarterTurn: true };
}
