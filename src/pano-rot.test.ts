// Rotation-model tests: pure math, no OpenCV — SO(3) round-trips, bundle
// adjustment recovering known cameras from synthetic matches, wave correction
// levelling a rolled rig, and the interior-rectangle crop.

import test from "node:test";
import assert from "node:assert/strict";

import {
  expSO3,
  logSO3,
  m3Mul,
  m3T,
  m3V,
  so3Orthonormalize,
  rotationFromHomography,
  bundleAdjust,
  waveCorrect,
  sweepAcross,
  yawOf,
  centerYaw,
  distortNorm,
  undistortNorm,
  lensReaches,
  lensFoldRadius,
  type BAPair,
  type Mat3,
  type Vec3,
} from "./pano-rot.ts";
import { largestInteriorRect } from "./rect.ts";

const deg = (d: number) => (d * Math.PI) / 180;

test("expSO3/logSO3 round-trip", () => {
  const cases: Vec3[] = [
    [0.3, -0.2, 0.5],
    [1e-8, 0, 0],
    [0, deg(45), 0],
    [deg(-20), deg(10), deg(5)],
  ];
  for (const r of cases) {
    const back = logSO3(expSO3(r));
    for (let i = 0; i < 3; i++)
      assert.ok(Math.abs(back[i] - r[i]) < 1e-7, `component ${i}: ${back[i]} vs ${r[i]}`);
  }
});

test("so3Orthonormalize projects a scaled/sheared matrix back to its rotation", () => {
  const R = expSO3([0.2, 0.7, -0.1]);
  const M = R.map((v) => v * 1.37); // uniform scale
  M[1] += 0.02; // small shear
  const back = so3Orthonormalize(M);
  for (let i = 0; i < 9; i++) assert.ok(Math.abs(back[i] - R[i]) < 0.03, `el ${i}`);
});

test("rotationFromHomography inverts the projection K·R·K⁻¹", () => {
  const f = 700;
  const R = expSO3([deg(2), deg(14), deg(-1)]);
  // H = K·R·K⁻¹ in centred px.
  const H: Mat3 = [
    R[0], R[1], R[2] * f,
    R[3], R[4], R[5] * f,
    R[6] / f, R[7] / f, R[8],
  ];
  const back = rotationFromHomography(H, f);
  for (let i = 0; i < 9; i++) assert.ok(Math.abs(back[i] - R[i]) < 1e-6, `el ${i}`);
});

/** Synthesize pairwise matches for a panning rig viewing far-away points,
 *  optionally through a distorting lens. */
function synthPairs(
  Rs: Mat3[],
  f: number,
  w: number,
  h: number,
  perPair = 120,
  noisePx = 0.4,
  k1 = 0,
  k2 = 0,
): BAPair[] {
  let seed = 1234567;
  const rnd = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  const project = (R: Mat3, d: Vec3): { x: number; y: number } | null => {
    const c = m3V(m3T(R), d);
    if (c[2] < 0.1) return null;
    const dn = distortNorm(c[0] / c[2], c[1] / c[2], k1, k2);
    const x = f * dn.x;
    const y = f * dn.y;
    return Math.abs(x) < w / 2 && Math.abs(y) < h / 2 ? { x, y } : null;
  };
  const pairs: BAPair[] = [];
  for (let i = 0; i < Rs.length - 1; i++) {
    const pts: BAPair["pts"] = [];
    let guard = 0;
    while (pts.length < perPair && guard++ < 20000) {
      // Random ray inside frame i's view, expressed in world coords.
      const px = (rnd() - 0.5) * w;
      const py = (rnd() - 0.5) * h;
      const d = m3V(Rs[i], [px / f, py / f, 1]);
      const a = project(Rs[i], d);
      const b = project(Rs[i + 1], d);
      if (!a || !b) continue;
      pts.push({
        xi: a.x + (rnd() - 0.5) * noisePx,
        yi: a.y + (rnd() - 0.5) * noisePx,
        xj: b.x + (rnd() - 0.5) * noisePx,
        yj: b.y + (rnd() - 0.5) * noisePx,
      });
    }
    pairs.push({ i, j: i + 1, pts });
  }
  return pairs;
}

test("bundleAdjust recovers rotations and focal from noisy matches", () => {
  const f = 820;
  const W = 1200;
  const H = 800;
  const truth: Mat3[] = [
    expSO3([0, 0, 0]),
    expSO3([deg(1.2), deg(21), deg(-0.8)]),
    expSO3([deg(-0.7), deg(41), deg(0.9)]),
    expSO3([deg(0.5), deg(62), deg(0.3)]),
  ];
  const pairs = synthPairs(truth, f, W, H);
  for (const p of pairs) assert.ok(p.pts.length >= 60, `pair ${p.i} has matches`);

  // Init like production: homography-chained rotations are a few degrees off
  // and the focal (EXIF or autocalib) some percent off.
  const init = truth.map((R, i) =>
    i === 0 ? expSO3([0, 0, 0]) : m3Mul(expSO3([deg(1.5), deg(-2.5), deg(1)]), R),
  );
  const { R, f: fEst, rmse } = bundleAdjust(pairs, init, f * 1.15);

  assert.ok(Math.abs(fEst - f) / f < 0.01, `focal ${fEst.toFixed(1)} ≈ ${f}`);
  assert.ok(rmse < 1.0, `converged to the noise floor (rmse ${rmse.toFixed(2)} px)`);
  for (let i = 1; i < truth.length; i++) {
    // Compare RELATIVE rotations (world gauge is arbitrary).
    const relT = m3Mul(m3T(truth[0]), truth[i]);
    const relE = m3Mul(m3T(R[0]), R[i]);
    const err = logSO3(m3Mul(m3T(relE), relT));
    const errDeg = (Math.hypot(...err) * 180) / Math.PI;
    assert.ok(errDeg < 0.1, `frame ${i} rotation within 0.1° (${errDeg.toFixed(3)}°)`);
  }
});

test("bundleAdjust holds the EXIF focal when matches only cover the ground", () => {
  // A landscape sweep: every match sits in the lower half of the frame (the
  // sky is featureless). Focal and r⁴ distortion are then nearly
  // interchangeable on the data alone — a 25% focal error with k2 ≈ 0.4 fits
  // the ground as well as the truth and splits the sky. The priors must keep
  // the solve on the physical side without pinning it.
  const f = 430;
  const W = 480;
  const H = 340;
  const K1 = -0.08;
  const truth: Mat3[] = [0, 40, 80, 120, 160, 200].map((yaw, i) =>
    m3Mul(expSO3([0, deg(yaw), 0]), expSO3([0, 0, deg(i % 2 ? -0.6 : 0.5)])),
  );
  const pairs = synthPairs(truth, f, W, H, 250, 0.5, K1, 0).map((pair) => ({
    ...pair,
    pts: pair.pts.filter((p) => p.yi > 0.05 * H && p.yj > 0.05 * H),
  }));
  for (const p of pairs) assert.ok(p.pts.length >= 80, `pair ${p.i} keeps ground matches (${p.pts.length})`);
  // EXIF focals are good to a percent or two; ground-only matches cannot
  // correct a larger error and should not be asked to.
  const priors = { focal: 0.05, k1: 1, k2: 0.05 };
  for (const fInit of [f, f * 1.01]) {
    const init = truth.map((R, i) =>
      i === 0 ? expSO3([0, 0, 0]) : m3Mul(expSO3([deg(0.4), deg(-1), deg(0.3)]), R),
    );
    const ba = bundleAdjust(pairs, init, fInit, priors);
    assert.ok(ba.rmse < 1.0, `converged (rmse ${ba.rmse.toFixed(2)})`);
    assert.ok(Math.abs(ba.f - f) / f < 0.02, `focal ${ba.f.toFixed(1)} stays near ${f} (init ${fInit.toFixed(0)})`);
    assert.ok(Math.abs(ba.k1 - K1) < 0.04, `k1 ${ba.k1.toFixed(3)} ≈ ${K1}`);
    assert.ok(Math.abs(ba.k2) < 0.06, `k2 ${ba.k2.toFixed(3)} stays small`);
    // A focal held a percent off rescales the sweep's yaw by that percent —
    // harmless for registration; only the exact-EXIF case pins rotations.
    if (fInit !== f) continue;
    for (let i = 1; i < truth.length; i++) {
      const relT = m3Mul(m3T(truth[0]), truth[i]);
      const relE = m3Mul(m3T(ba.R[0]), ba.R[i]);
      const errDeg = (Math.hypot(...logSO3(m3Mul(m3T(relE), relT))) * 180) / Math.PI;
      assert.ok(errDeg < 0.1, `frame ${i} rotation within 0.1° (${errDeg.toFixed(3)}°)`);
    }
  }
});

// The 16 mm portrait frames of a hand-held row (2670 × 4000, red-label set
// in the app): their corner sits 1.297 focal lengths from the centre.
const PORTRAIT_CORNER = 1.297;

test("lensReaches tells a lens that folds before the frame corner from one that maps it one-to-one", () => {
  // The fit the full-size run gave: the r⁴ term turns the model back at
  // r ≈ 1.10, so the corners were smeared outward along radii.
  assert.equal(lensReaches(3.1e-5, -0.0556, PORTRAIT_CORNER), false);
  // The preview's fit of the same lens: barrel, steadily increasing.
  assert.equal(lensReaches(-0.133, 0.0153, PORTRAIT_CORNER), true);
  assert.equal(lensReaches(0, 0, PORTRAIT_CORNER), true);
});

test("lensFoldRadius is where the lens model stops increasing", () => {
  assert.equal(lensFoldRadius(-0.133, 0.0153), Infinity);
  const r = lensFoldRadius(0, -0.0556);
  assert.ok(Math.abs(r - Math.pow(1 / (5 * 0.0556), 0.25)) < 0.01, `fold at ${r.toFixed(3)}`);
});

/** Distorted radius where a lens model folds (Infinity when it never does). */
const foldsAt = (k1: number, k2: number): number => {
  const r = lensFoldRadius(k1, k2);
  return isFinite(r) ? r * (1 + k1 * r * r + k2 * r ** 4) : Infinity;
};

test("bundleAdjust won't fold the lens inside the frame, even when the matches ask for it", () => {
  // Matches made by a lens that turns back at r ≈ 1.10 — the fit the full-size
  // run fell into — stop short of the 1.297 corner. Fitted freely they buy a
  // model that smears the corners outward; held to the frame they must not.
  const f = 556;
  const W = 801;
  const H = 1200;
  const corner = Math.hypot(W / 2, H / 2);
  const truth: Mat3[] = [0, 28, 56].map((yaw, i) => m3Mul(expSO3([0, deg(yaw), 0]), expSO3([0, 0, deg(i % 2 ? -0.5 : 0.4)])));
  const pairs = synthPairs(truth, f, W, H, 250, 0.4, 0, -0.0556);
  const init = truth.map((R, i) => (i === 0 ? expSO3([0, 0, 0]) : m3Mul(expSO3([deg(0.4), deg(-1), deg(0.3)]), R)));
  const ba = bundleAdjust(pairs, init, f, { focal: 0.05, k1: 1, k2: 0.05, frameRadius: corner });
  assert.ok(foldsAt(ba.k1, ba.k2) >= corner / ba.f, `k1 ${ba.k1.toFixed(3)} k2 ${ba.k2.toFixed(4)} fold at ${foldsAt(ba.k1, ba.k2).toFixed(3)}, past the ${(corner / ba.f).toFixed(3)} corner`);
});

/** Spread, in degrees, of the frames' viewing directions across and up/down. */
function sweep(Rs: Mat3[]): { across: number; upDown: number } {
  const yaws = Rs.map((R) => (Math.atan2(R[2], R[8]) * 180) / Math.PI);
  const pitches = Rs.map((R) => (Math.asin(Math.max(-1, Math.min(1, R[5]))) * 180) / Math.PI);
  return { across: Math.max(...yaws) - Math.min(...yaws), upDown: Math.max(...pitches) - Math.min(...pitches) };
}

test("sweepAcross turns a floor-to-ceiling sweep into a row, and says so", () => {
  // A round room shot from the floor up to the dome (2024 01 04): the row is
  // vertical. Stitched on an upright cylinder it kept only the band all
  // three frames share, and a shoreline tilted from rocks to sky came out
  // with its horizon bent into a bowl.
  const rig = [0, 30, 60].map((t, i) => m3Mul(expSO3([deg(-t), 0, 0]), expSO3([0, deg(i * 0.4), 0])));
  const { Rs, quarterTurn } = sweepAcross(rig);
  assert.equal(quarterTurn, true);
  const s = sweep(Rs);
  assert.ok(s.across > 55 && s.upDown < 3, `now a row (across ${s.across.toFixed(1)}°, up/down ${s.upDown.toFixed(1)}°)`);
});

test("sweepAcross leaves a side-to-side row alone", () => {
  const rig = [0, 30, 60].map((y, i) => m3Mul(expSO3([0, deg(y), 0]), expSO3([deg(i * 0.5), 0, 0])));
  const { Rs, quarterTurn } = sweepAcross(rig);
  assert.equal(quarterTurn, false);
  Rs.forEach((R, i) => assert.deepEqual(R, rig[i]));
});

test("bundleAdjust held to the frame still finds a barrel lens whose matches miss the corners", () => {
  // The preview's fit of the 16 mm lens. Featureless sky leaves the corners
  // unmatched; holding the lens to the frame must not cost the true answer.
  const f = 556;
  const W = 801;
  const H = 1200;
  const corner = Math.hypot(W / 2, H / 2);
  const truth: Mat3[] = [0, 28, 56, 84].map((yaw, i) => m3Mul(expSO3([deg(i % 2 ? 1.5 : -1), deg(yaw), 0]), expSO3([0, 0, deg(i % 2 ? -0.5 : 0.4)])));
  const pairs = synthPairs(truth, f, W, H, 250, 0.4, -0.133, 0.0153).map((pair) => ({
    ...pair,
    pts: pair.pts.filter((p) => Math.hypot(p.xi, p.yi) < 0.8 * corner && Math.hypot(p.xj, p.yj) < 0.8 * corner),
  }));
  const init = truth.map((R, i) => (i === 0 ? expSO3([0, 0, 0]) : m3Mul(expSO3([deg(0.4), deg(-1), deg(0.3)]), R)));
  for (const fInit of [f * 0.96, f * 1.04]) {
    const ba = bundleAdjust(pairs, init, fInit, { focal: 0.15, k1: 1, k2: 0.05, frameRadius: corner });
    assert.ok(ba.rmse < 0.6, `fits (rmse ${ba.rmse.toFixed(2)})`);
    assert.ok(Math.abs(ba.f - f) / f < 0.01, `focal ${ba.f.toFixed(1)}`);
    assert.ok(Math.abs(ba.k1 + 0.133) < 0.02, `k1 ${ba.k1.toFixed(3)}`);
  }
});

test("distortNorm/undistortNorm invert each other at wide-angle radii", () => {
  for (const [k1, k2] of [[-0.18, 0.03], [0.1, -0.02], [0, 0]]) {
    for (const r of [0.1, 0.4, 0.7]) {
      const d = distortNorm(r, r * 0.6, k1, k2);
      const u = undistortNorm(d.x, d.y, k1, k2);
      assert.ok(Math.hypot(u.x - r, u.y - r * 0.6) < 2e-3, `k1=${k1} r=${r}`);
    }
  }
});

test("bundleAdjust self-calibrates barrel distortion from matches", () => {
  const f = 700;
  const W = 1400; // wide sensor: matches reach the distorted corners
  const H = 1000;
  const K1 = -0.15;
  const K2 = 0.03;
  const truth: Mat3[] = [
    expSO3([0, 0, 0]),
    expSO3([deg(0.8), deg(24), deg(-0.5)]),
    expSO3([deg(-0.4), deg(47), deg(0.7)]),
  ];
  const pairs = synthPairs(truth, f, W, H, 200, 0.3, K1, K2);
  const init = truth.map((R, i) =>
    i === 0 ? expSO3([0, 0, 0]) : m3Mul(expSO3([deg(-1.5), deg(2), deg(-0.8)]), R),
  );
  const ba = bundleAdjust(pairs, init, f * 1.1);
  assert.ok(ba.rmse < 1.0, `converged (rmse ${ba.rmse.toFixed(2)})`);
  assert.ok(Math.abs(ba.f - f) / f < 0.02, `focal ${ba.f.toFixed(1)}`);
  assert.ok(Math.abs(ba.k1 - K1) < 0.03, `k1 ${ba.k1.toFixed(3)} ≈ ${K1}`);
});

test("waveCorrect levels a uniformly rolled rig; centerYaw zeroes the anchor", () => {
  const roll = expSO3([0, 0, deg(4)]); // rig tilted 4° about the optical axis
  const rig = [0, 25, 50].map((y) => m3Mul(roll, expSO3([0, deg(y), 0])));
  const levelled = waveCorrect(rig);
  for (const R of levelled) {
    // Camera x-axis back in the horizontal plane: world-y component ≈ 0.
    assert.ok(Math.abs(R[3]) < 1e-6, `x-axis level (${R[3]})`);
  }
  const centred = centerYaw(levelled, 1);
  assert.ok(Math.abs(yawOf(centred[1])) < 1e-9, "anchor yaw zeroed");
});

/** A camera from its world x-axis and forward axis (y = z × x, re-orthonormalized). */
function cameraFrom(x: Vec3, z: Vec3): Mat3 {
  const y: Vec3 = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return so3Orthonormalize([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]);
}

test("waveCorrect keeps frames that barely pan looking at the horizon", () => {
  // The six cameras the bundle adjustment gave in the app for a panorama
  // merged with its own five source frames: one view, under a degree of
  // jitter. Their x-axes sweep nothing, so they can't say where up is, and
  // reading "up" off the noise turned the cameras to face along the
  // cylinder's axis (a 10372 × 10374 canvas from 3000 × 2000 frames).
  const xs: Vec3[] = [[1, 0, 0], [0.9999, -0.0109, -0.0026], [0.9999, -0.0121, -0.0053], [0.9999, -0.0123, -0.0032], [0.9999, -0.0124, -0.001], [0.9999, -0.0131, 0.0009]];
  const zs: Vec3[] = [[0, 0, 1], [0.0025, -0.0052, 1], [0.0053, -0.0017, 1], [0.0032, 0.0034, 1], [0.001, 0.0041, 1], [-0.0007, 0.0081, 1]];
  const levelled = waveCorrect(xs.map((x, i) => cameraFrom(x, zs[i])));
  for (const R of levelled) assert.ok(Math.abs(R[5]) < 0.02, `forward axis stays level (world-y ${R[5].toFixed(3)})`);
});

test("waveCorrect leaves an upright panorama tilted as shot, only levelling its roll", () => {
  // Tilting up a tower: the x-axes stay put (bar roll jitter), so the sweep
  // gives no horizon and the tilt between frames must survive.
  const jitter = [0.3, -0.2, 0.25];
  const rig = [0, 20, 40].map((t, i) => m3Mul(expSO3([deg(-t), 0, 0]), expSO3([0, 0, deg(jitter[i])])));
  const levelled = waveCorrect(rig);
  levelled.forEach((R, i) => {
    assert.ok(Math.abs(R[5] - rig[i][5]) < 0.02, `frame ${i} keeps its tilt (world-y ${R[5].toFixed(3)} vs ${rig[i][5].toFixed(3)})`);
    assert.ok(Math.abs(R[3]) < 0.01, `frame ${i} x-axis level (${R[3].toFixed(4)})`);
  });
});

test("largestInteriorRect finds the full-coverage core of a bowtie mask", () => {
  // 40×20 mask covered everywhere except triangular top-left / bottom-right
  // corner wedges (what a rotated frame's coverage looks like).
  const w = 40;
  const h = 20;
  const mask = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (x + y < 8) mask[y * w + x] = 0; // top-left wedge
      if (w - 1 - x + (h - 1 - y) < 8) mask[y * w + x] = 0; // bottom-right wedge
    }
  // Optimum for these wedges is the 24×20 core (60% of the area) — full width
  // and full height are both blocked by a wedge somewhere.
  const r = largestInteriorRect(mask, w, h);
  assert.ok(r.w * r.h >= 480, `finds the optimum (${r.w}×${r.h})`);
  for (let y = r.y; y < r.y + r.h; y++)
    for (let x = r.x; x < r.x + r.w; x++)
      assert.equal(mask[y * w + x], 255, `rect stays inside coverage at ${x},${y}`);
  // Degenerate: nothing covered.
  const empty = largestInteriorRect(new Uint8Array(12), 4, 3);
  assert.equal(empty.w * empty.h, 0);
});
