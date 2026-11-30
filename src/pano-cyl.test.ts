// Cylindrical-model tests against the real OpenCV build: focal recovery from a
// synthetic rotation homography, translation RANSAC under outliers, cylinder map
// invariants, gain solving, and an end-to-end stitch of frames synthesized from a
// known unwrapped texture (strip path forced to multiple strips).

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { gunzipSync } from "node:zlib";
import { readFileSync } from "node:fs";

import type { CV, Mat } from "./cv.ts";
import {
  centerHomography,
  focalsFromHomography,
  estimateFocalFromHomographies,
  cylinderSize,
  cylinderMaps,
  planarFromCylinderMaps,
  estimateExposureGamma,
  planStrips,
  blurRenormMasks,
  seamMasks,
  stitchCylindrical,
  type CylFrameSource,
} from "./pano-cyl.ts";
import { undistortNorm } from "./pano-rot.ts";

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

test("focalsFromHomography recovers f from a rotation homography", () => {
  // H = K · Ry(θy) · Rx(θx) · K⁻¹ in centred coords, K = diag(f, f, 1). A pure
  // single-axis rotation is exactly degenerate for the closed form (d1 = 0 —
  // upstream OpenCV fails it too); a touch of pitch, as in any real pan, makes
  // every term live.
  const f = 800;
  const ty = (8 * Math.PI) / 180;
  const tx = (1.5 * Math.PI) / 180;
  const cy = Math.cos(ty), sy = Math.sin(ty);
  const cx = Math.cos(tx), sx = Math.sin(tx);
  // R = Ry·Rx (row-major).
  const R = [
    cy, sy * sx, sy * cx,
    0, cx, -sx,
    -sy, cy * sx, cy * cx,
  ];
  const H = [
    R[0], R[1], R[2] * f,
    R[3], R[4], R[5] * f,
    R[6] / f, R[7] / f, R[8],
  ];
  const { f0, f1 } = focalsFromHomography(H);
  const est = estimateFocalFromHomographies([H]);
  assert.ok(f0 || f1, "at least one estimate");
  assert.ok(Math.abs(est - f) / f < 0.02, `estimated ${est.toFixed(1)} ≈ ${f}`);
});

test("centerHomography re-centres a pixel-coords translation", () => {
  // Pure pixel translation by (10, 4) between equal-size images stays a pure
  // translation after centring.
  const H = [1, 0, 10, 0, 1, 4, 0, 0, 1];
  const Hc = centerHomography(H, 200, 100, 200, 100);
  assert.ok(Math.abs(Hc[2] - 10) < 1e-9 && Math.abs(Hc[5] - 4) < 1e-9);
});

test("cylinder maps: centre row and column are fixed points", () => {
  const W = 320, H = 200, f = 300;
  const { w: outW, h: outH } = cylinderSize(W, H, f);
  const { mapX, mapY } = cylinderMaps(cv, W, H, f, 0, outH);
  const midRow = outH >> 1;
  const midCol = outW >> 1;
  // Centre row (v=0) samples y=cy everywhere; centre column samples x=cx.
  assert.ok(Math.abs(mapY.data32F[midRow * outW + 10] - H / 2) < 1.0);
  assert.ok(Math.abs(mapX.data32F[5 * outW + midCol] - W / 2) < 1.0);
  // Width shrinks under cylindrical projection.
  assert.ok(outW < W && outW > W * 0.8, `outW ${outW}`);
  mapX.delete(); mapY.delete();
});

test("estimateExposureGamma equalizes an AE step via the overlap, EXIF as fallback", () => {
  const w = 90, h = 60;
  // Frame B is one gamma-space stop under A (÷2); the middle third overlaps.
  const A8 = new cv.Mat(h, w, cv.CV_8UC3, new cv.Scalar(160, 160, 160));
  const B8 = new cv.Mat(h, w, cv.CV_8UC3, new cv.Scalar(80, 80, 80));
  const covA = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
  const covB = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
  {
    const ra = covA.roi(new cv.Rect(0, 0, (2 * w) / 3, h));
    ra.setTo(new cv.Scalar(255));
    ra.delete();
    const rb = covB.roi(new cv.Rect(w / 3, 0, (2 * w) / 3, h));
    rb.setTo(new cv.Scalar(255));
    rb.delete();
  }
  const g = estimateExposureGamma(cv, [A8, B8], [covA, covB], [null, null]);
  assert.ok(Math.abs(g[1] / g[0] - 2) < 0.1, `overlap ratio recovered (${(g[1] / g[0]).toFixed(2)})`);

  // No overlap → the EXIF exposure ratio votes instead: 4× linear ≈ 1.88 gamma.
  const covNone = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
  const gExif = estimateExposureGamma(cv, [A8, B8], [covA, covNone], [4, 1]);
  assert.ok(
    Math.abs(gExif[1] / gExif[0] - Math.pow(4, 1 / 2.2)) < 0.05,
    `EXIF fallback used (${(gExif[1] / gExif[0]).toFixed(2)})`,
  );
  // No overlap AND no EXIF → no correction invented.
  const gNone = estimateExposureGamma(cv, [A8, B8], [covA, covNone], [null, null]);
  assert.ok(Math.abs(gNone[1] / gNone[0] - 1) < 1e-9, "neutral without evidence");
  [A8, B8, covA, covB, covNone].forEach((m) => m.delete());
});

test("planStrips covers the canvas, adapts depth, respects the budget", () => {
  const plan = planStrips(14000, 2667, 850e6);
  assert.ok(plan, "plannable");
  assert.ok(plan!.strips.length >= 2, "large canvas splits");
  assert.equal(plan!.strips[0].y, 0);
  const total = plan!.strips.reduce((s, x) => s + x.h, 0);
  assert.equal(total, 2667);
  assert.equal(plan!.margin, 1 << plan!.levels);

  // Very wide canvas: pyramid depth backs off instead of failing outright.
  const wide = planStrips(80000, 4600, 850e6);
  assert.ok(wide, "80k px canvas still plannable");
  assert.ok(wide!.levels < 6 && wide!.levels >= 3, `adaptive levels (${wide!.levels})`);
});

test("seamMasks keeps hikers whole when hand-held parallax misregisters the texture around them", () => {
  // Real low-res warps of two frames from a hand-held stairway row (yellow
  // label, 2020 06 14), cropped: u16 width, u16 height, frame 0 and 1 RGB,
  // then their coverage. Close railings and foliage shift between the shots,
  // so compared sharp the frames disagreed everywhere and the cut lost sight
  // of the hikers: it split the man in the blue cap at the waist and left a
  // sliver of the red hat. Each hiker must come from one frame.
  const buf = gunzipSync(readFileSync(new URL("./test-support/stairway-hikers.bin.gz", import.meta.url)));
  const W = buf.readUInt16LE(0);
  const H = buf.readUInt16LE(2);
  let at = 4;
  const take = (n: number) => buf.subarray(at, (at += n));
  const warps = [take(W * H * 3), take(W * H * 3)].map((b) => cv.matFromArray(H, W, cv.CV_8UC3, b));
  const covs = [take(W * H), take(W * H)].map((b) => cv.matFromArray(H, W, cv.CV_8UC1, b));
  const masks = seamMasks(cv, warps, covs);
  const hikers: Record<string, [number, number, number, number]> = {
    "red hat": [62, 110, 115, 240],
    "blue cap": [95, 78, 120, 125],
  };
  for (const [name, [x0, y0, x1, y1]] of Object.entries(hikers)) {
    let own0 = 0;
    let own1 = 0;
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) {
        if (masks[0].data32F[y * W + x] > 0.5) own0++;
        else own1++;
      }
    assert.ok(Math.min(own0, own1) / (own0 + own1) < 0.01, `${name} hiker from one frame (${own0} px of frame 0, ${own1} of frame 1)`);
  }
  for (const m of [...warps, ...covs, ...masks]) m.delete();
});

test("blurRenormMasks keeps a cloud that drifted between frames whole at the coarse levels", () => {
  // Two frames cover a low-res canvas of sky; the seam runs down x = 80. A
  // cloud sits just past the seam in frame 1 and had drifted out of frame 0's
  // view. The wide coarse cross-fade mixed it with frame 0's clear sky — a
  // translucent ghost cloud (the red-label 16 mm row). Where the sky agrees,
  // the cross-fade must stay wide and smooth.
  const W = 160;
  const H = 120;
  const SEAM = 80;
  const sky = [70, 130, 210];
  const cloud = { x: SEAM + 10, y: 80, r: 9 };
  const warp = (withCloud: boolean): Mat => {
    const m = new cv.Mat(H, W, cv.CV_8UC3, new cv.Scalar(...sky));
    const d = m.data;
    if (withCloud)
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          if (Math.hypot(x - cloud.x, y - cloud.y) <= cloud.r) d.set([235, 238, 242], (y * W + x) * 3);
    return m;
  };
  const owner = (i: number): Mat => {
    const m = new cv.Mat(H, W, cv.CV_32FC1, new cv.Scalar(0));
    const d = m.data32F;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) d[y * W + x] = (x < SEAM) === (i === 0) ? 1 : 0;
    return m;
  };
  const covs = [0, 1].map(() => new cv.Mat(H, W, cv.CV_8UC1, new cv.Scalar(255)));
  const warps = [warp(false), warp(true)];
  const masks = [owner(0), owner(1)];
  const coarse = blurRenormMasks(cv, masks, covs, warps);
  const w1 = (x: number, y: number) => coarse[1].data32F[y * W + x];
  assert.ok(w1(cloud.x, cloud.y) > 0.97, `cloud keeps its frame (${w1(cloud.x, cloud.y).toFixed(3)})`);
  assert.ok(w1(cloud.x - cloud.r + 1, cloud.y) > 0.97, `cloud edge too (${w1(cloud.x - cloud.r + 1, cloud.y).toFixed(3)})`);
  assert.ok(w1(SEAM + 4, 15) > 0.2 && w1(SEAM + 4, 15) < 0.8, `clear sky still cross-fades (${w1(SEAM + 4, 15).toFixed(3)})`);
  for (const m of [...covs, ...warps, ...masks, ...coarse]) m.delete();
});

/** Three frames of a known unwrapped scene panned across a cylinder, with
 *  every real-world defect that shows as ghosting, stepped seams or
 *  brightness bands when unhandled. */
function synthPanRow(): { frames: Mat[]; texture: Mat; FW: number; FH: number; f: number } {
  // Unwrapped scene texture (rich random blocks so ORB matches).
  const TW = 900, TH = 240;
  let seed = 24681357;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new cv.Mat(TH / 4, TW / 4, cv.CV_8UC3);
  for (let i = 0; i < low.data.length; i++) low.data[i] = (rnd() * 256) | 0;
  const texture = new cv.Mat();
  cv.resize(low, texture, new cv.Size(TW, TH), 0, 0, cv.INTER_NEAREST);
  low.delete();

  // Three planar frames looking at the cylinder at different pan angles — with
  // per-frame camera ROLL, lens BARREL DISTORTION, VIGNETTE and an
  // AUTO-EXPOSURE sweep (a whole stop down by the last frame): every
  // real-world defect that shows as ghosting, stepped seams or brightness
  // bands when unhandled.
  const FW = 320, FH = 200, f = 300;
  const K1 = -0.1; // barrel — the stitcher must self-calibrate this
  // Per-frame NONLINEAR response (γ) on top of the exposure sweep — the
  // tone-curve mismatch that shows as brightness bands along seams unless the
  // response LUTs equalize it.
  const shots = [
    { du: -150, roll: 0.6, exposure: 1.0, gamma: 1.0 },
    { du: 0, roll: -0.8, exposure: 0.72, gamma: 1.12 },
    { du: 150, roll: 0.5, exposure: 0.5, gamma: 1.22 },
  ];
  const frames: Mat[] = shots.map(({ du, roll, exposure, gamma }) => {
    // Rolled camera: rotate the sensor plane before the cylinder mapping. The
    // captured pixel grid is DISTORTED, so undo the lens to find the ray.
    const th = (roll * Math.PI) / 180;
    const cr = Math.cos(th);
    const sr = Math.sin(th);
    const mapX = new cv.Mat(FH, FW, cv.CV_32FC1);
    const mapY = new cv.Mat(FH, FW, cv.CV_32FC1);
    for (let r = 0; r < FH; r++) {
      const yd = r - FH / 2;
      for (let c = 0; c < FW; c++) {
        const xd = c - FW / 2;
        const u = undistortNorm(xd / f, yd / f, K1, 0);
        const x0 = u.x * f;
        const y0 = u.y * f;
        const x = cr * x0 - sr * y0;
        const y = sr * x0 + cr * y0;
        const d = Math.sqrt(x * x + f * f);
        const idx = r * FW + c;
        mapX.data32F[idx] = f * Math.atan(x / f) + du + TW / 2;
        mapY.data32F[idx] = (f * y) / d + TH / 2;
      }
    }
    const frame = new cv.Mat();
    cv.remap(texture, frame, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
    mapX.delete(); mapY.delete();
    // Vignette (30% radial falloff), the AE exposure factor, and the frame's
    // nonlinear response curve.
    const d = frame.data;
    const rMax = Math.hypot(FW / 2, FH / 2);
    for (let r = 0; r < FH; r++)
      for (let c = 0; c < FW; c++) {
        const fall = exposure * (1 - 0.3 * (Math.hypot(c - FW / 2, r - FH / 2) / rMax) ** 2);
        const i3 = (r * FW + c) * 3;
        for (let ch = 0; ch < 3; ch++)
          d[i3 + ch] = Math.round(255 * Math.pow((d[i3 + ch] * fall) / 255, gamma));
      }
    return frame;
  });

  return { frames, texture, FW, FH, f };
}

test("end-to-end: cylindrical stitch reconstructs a known unwrapped scene", async () => {
  const { frames, texture, FW, FH, f } = synthPanRow();

  const sources: CylFrameSource[] = frames.map((frame) => ({
    width: FW,
    height: FH,
    focal35: (f / FW) * 36, // exact EXIF-style focal
    decodeRows: (sy: number, sh: number) => {
      const roi = frame.roi(new cv.Rect(0, sy, FW, sh));
      const out = roi.clone();
      roi.delete();
      return Promise.resolve(out);
    },
    decodeSmall: () => Promise.resolve(frame.clone()), // already small
  }));

  // Collect strips; tiny budget forces several so strip handling is exercised.
  const stripRows: { y: number; h: number; w: number; data: Uint16Array }[] = [];
  const { canvasW, canvasH } = await stitchCylindrical(cv, sources, {
    nfeatures: 3000,
    straighten: true,
    seams: true,
    memoryBudget: 20e6,
    emitStrip: (y, h, w, data) => stripRows.push({ y, h, w, data }),
  });

  assert.ok(stripRows.length >= 2, `multiple strips (${stripRows.length})`);
  const cylW = cylinderSize(FW, FH, f).w;
  assert.ok(canvasW > cylW * 1.7, `canvas ${canvasW} spans ~3 frames (frame ${cylW})`);
  assert.ok(canvasH > FH * 0.7, `canvas height ${canvasH}`);

  // Reassemble and check basic integrity: full coverage (no black seam rows)
  // and strips agree at their boundaries.
  const assembled = new Uint16Array(canvasW * canvasH * 3);
  for (const s of stripRows) assembled.set(s.data, s.y * canvasW * 3);
  const rowMean = (y: number) => {
    let sum = 0;
    for (let i = y * canvasW * 3; i < (y + 1) * canvasW * 3; i++) sum += assembled[i];
    return sum / (canvasW * 3);
  };
  for (let y = 2; y < canvasH - 2; y++)
    assert.ok(rowMean(y) > 2000, `row ${y} not empty (${rowMean(y).toFixed(0)})`);
  for (const s of stripRows.slice(1)) {
    const above = rowMean(s.y - 1);
    const below = rowMean(s.y);
    assert.ok(
      Math.abs(above - below) / Math.max(above, below) < 0.25,
      `strip boundary at ${s.y} continuous (${above.toFixed(0)} vs ${below.toFixed(0)})`,
    );
  }

  // No exposure banding: the texture is statistically uniform, so column-band
  // means must stay flat across the whole sweep — an uncompensated 1-stop AE
  // step would show as a ~30%+ jump between adjacent bands (the 4-px random
  // blocks themselves scatter band means by ~7%; the smooth-sky test below
  // is the sensitive one).
  const bandW = 16;
  const bandMean = (x0: number) => {
    let sum = 0;
    let cnt = 0;
    for (let y = 0; y < canvasH; y++)
      for (let x = x0; x < x0 + bandW; x++) {
        const i3 = (y * canvasW + x) * 3;
        sum += assembled[i3] + assembled[i3 + 1] + assembled[i3 + 2];
        cnt += 3;
      }
    return sum / cnt;
  };
  for (let x = 8; x + 2 * bandW < canvasW - 8; x += bandW) {
    const a = bandMean(x);
    const b = bandMean(x + bandW);
    assert.ok(
      Math.abs(a - b) / Math.max(a, b) < 0.15,
      `no exposure band at x≈${x + bandW} (${a.toFixed(0)} vs ${b.toFixed(0)})`,
    );
  }

  // Colour fidelity: the photometry is luma-driven with bounded channel
  // gains, so the mosaic must keep the reference frame's colour balance —
  // no invented casts, however far the sweep's exposure and response drift.
  const channelMeans = (data: ArrayLike<number>, stride: number, scale: number): number[] => {
    const s = [0, 0, 0];
    let c = 0;
    for (let i = 0; i + 2 < data.length; i += 3 * stride) {
      s[0] += data[i]; s[1] += data[i + 1]; s[2] += data[i + 2]; c++;
    }
    return s.map((v) => v / c / scale);
  };
  const refMean = channelMeans(frames[1].data, 1, 1);
  const panoMean = channelMeans(assembled, 4, 257);
  for (const [num, den, name] of [[0, 1, "R/G"], [2, 1, "B/G"]] as const) {
    const ref = refMean[num] / refMean[den];
    const got = panoMean[num] / panoMean[den];
    assert.ok(Math.abs(got - ref) / ref < 0.04, `${name} ${got.toFixed(3)} matches the reference frame's ${ref.toFixed(3)}`);
  }

  frames.forEach((m) => m.delete());
  texture.delete();
});

test("end-to-end: a row tilted floor to ceiling stitches tall, from portrait frames", async () => {
  // The same row with the camera held on its side: portrait frames sweeping
  // up and down (a round room from floor to dome, a shore from rocks to sky).
  // It came out as the thin band all three frames share, or not at all, and
  // portrait frames read their EXIF focal against the short side.
  const { frames: across, texture, FW, FH, f } = synthPanRow();
  const frames = across.map((m) => {
    // A quarter turn anticlockwise: the sweep now runs up the sensor.
    const out = new cv.Mat(FW, FH, cv.CV_8UC3);
    for (let y = 0; y < FH; y++)
      for (let x = 0; x < FW; x++) out.data.set(m.data.subarray((y * FW + x) * 3, (y * FW + x) * 3 + 3), ((FW - 1 - x) * FH + y) * 3);
    m.delete();
    return out;
  });
  const sources: CylFrameSource[] = frames.map((frame) => ({
    width: FH,
    height: FW,
    focal35: (f / FW) * 36, // the 35 mm equivalent refers to the long side
    decodeRows: (sy: number, sh: number) => {
      const roi = frame.roi(new cv.Rect(0, sy, FH, sh));
      const out = roi.clone();
      roi.delete();
      return Promise.resolve(out);
    },
    decodeSmall: () => Promise.resolve(frame.clone()),
  }));
  const geometry: { focalSmall?: number } = {};
  const { canvasW, canvasH, quarterTurn } = await stitchCylindrical(cv, sources, {
    nfeatures: 3000,
    straighten: true,
    seams: true,
    memoryBudget: 20e6,
    emitStrip: () => undefined,
    onDebug: (stage, info) => {
      if (stage === "geometry") geometry.focalSmall = info.focalSmall as number;
    },
  });
  assert.equal(quarterTurn, true, "stitched as a row across, to be turned upright");
  const cylW = cylinderSize(FW, FH, f).w;
  assert.ok(canvasW > cylW * 1.7, `the sweep spans ~3 frames (${canvasW} vs a frame's ${cylW})`);
  assert.ok(canvasH > FH * 0.7, `the frames' width survives the crop (${canvasH})`);
  assert.ok(Math.abs(geometry.focalSmall! - f) / f < 0.03, `focal ${geometry.focalSmall!.toFixed(1)} ≈ ${f}`);
  frames.forEach((m) => m.delete());
  texture.delete();
});

test("end-to-end: a smooth sky stays seamless across an exposure/vignette sweep", async () => {
  // The unforgiving case: a horizontally uniform sky gradient over textured
  // ground. Every residual — a photometric mismatch, a blend that leaks a
  // frame's black or mirrored filler past its coverage edge, a misplaced
  // seam mask — shows up as a column-to-column step in the sky, where the
  // truth has none.
  const TW = 900, TH = 240, HORIZON = 130;
  let seed = 8675309;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const texture = new cv.Mat(TH, TW, cv.CV_8UC3);
  for (let y = 0; y < TH; y++)
    for (let x = 0; x < TW; x++) {
      const i = (y * TW + x) * 3;
      if (y < HORIZON) {
        const t = y / HORIZON;
        texture.data[i] = Math.round(60 + 120 * t);
        texture.data[i + 1] = Math.round(110 + 90 * t);
        texture.data[i + 2] = Math.round(190 + 30 * t);
      } else {
        const n = rnd();
        texture.data[i] = Math.round(30 + 60 * n);
        texture.data[i + 1] = Math.round(50 + 90 * n);
        texture.data[i + 2] = Math.round(25 + 50 * n);
      }
    }
  // Ground texture needs corners: nearest-upscale 3-px blocks below the horizon.
  {
    const low = new cv.Mat();
    const groundRoi = texture.roi(new cv.Rect(0, HORIZON, TW, TH - HORIZON));
    cv.resize(groundRoi, low, new cv.Size(TW / 3, (TH - HORIZON) / 2), 0, 0, cv.INTER_NEAREST);
    const up = new cv.Mat();
    cv.resize(low, up, new cv.Size(TW, TH - HORIZON), 0, 0, cv.INTER_NEAREST);
    up.copyTo(groundRoi);
    groundRoi.delete(); low.delete(); up.delete();
  }

  const FW = 320, FH = 200, f = 300;
  const K1 = -0.1;
  const shots = [
    { du: -150, roll: 0.6, exposure: 1.0, gamma: 1.0 },
    { du: 0, roll: -0.8, exposure: 0.72, gamma: 1.12 },
    { du: 150, roll: 0.5, exposure: 0.5, gamma: 1.22 },
  ];
  const frames: Mat[] = shots.map(({ du, roll, exposure, gamma }) => {
    const th = (roll * Math.PI) / 180;
    const cr = Math.cos(th);
    const sr = Math.sin(th);
    const mapX = new cv.Mat(FH, FW, cv.CV_32FC1);
    const mapY = new cv.Mat(FH, FW, cv.CV_32FC1);
    for (let r = 0; r < FH; r++)
      for (let c = 0; c < FW; c++) {
        const u = undistortNorm((c - FW / 2) / f, (r - FH / 2) / f, K1, 0);
        const x0 = u.x * f;
        const y0 = u.y * f;
        const x = cr * x0 - sr * y0;
        const y = sr * x0 + cr * y0;
        const idx = r * FW + c;
        mapX.data32F[idx] = f * Math.atan(x / f) + du + TW / 2;
        mapY.data32F[idx] = (f * y) / Math.sqrt(x * x + f * f) + TH / 2;
      }
    const frame = new cv.Mat();
    cv.remap(texture, frame, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
    mapX.delete(); mapY.delete();
    const d = frame.data;
    const rMax = Math.hypot(FW / 2, FH / 2);
    for (let r = 0; r < FH; r++)
      for (let c = 0; c < FW; c++) {
        const fall = exposure * (1 - 0.3 * (Math.hypot(c - FW / 2, r - FH / 2) / rMax) ** 2);
        const i3 = (r * FW + c) * 3;
        for (let ch = 0; ch < 3; ch++)
          d[i3 + ch] = Math.round(255 * Math.pow((d[i3 + ch] * fall) / 255, gamma));
      }
    return frame;
  });
  const sources: CylFrameSource[] = frames.map((frame) => ({
    width: FW,
    height: FH,
    focal35: (f / FW) * 36,
    decodeRows: (sy: number, sh: number) => {
      const roi = frame.roi(new cv.Rect(0, sy, FW, sh));
      const out = roi.clone();
      roi.delete();
      return Promise.resolve(out);
    },
    decodeSmall: () => Promise.resolve(frame.clone()),
  }));

  for (const seams of [true, false]) {
    const stripRows: { y: number; data: Uint16Array }[] = [];
    const { canvasW, canvasH } = await stitchCylindrical(cv, sources, {
      nfeatures: 3000,
      straighten: true,
      seams,
      memoryBudget: 20e6,
      emitStrip: (y, _h, _w, data) => stripRows.push({ y, data }),
    });
    const assembled = new Uint16Array(canvasW * canvasH * 3);
    for (const s of stripRows) assembled.set(s.data, s.y * canvasW * 3);
    // Sky rows only (the horizon sits ~55% down); 8-px column bands.
    const y1 = Math.floor(canvasH * 0.4);
    const bandMean = (x0: number) => {
      let sum = 0;
      let cnt = 0;
      for (let y = 4; y < y1; y++)
        for (let x = x0; x < x0 + 8; x++) {
          const i3 = (y * canvasW + x) * 3;
          sum += assembled[i3] + assembled[i3 + 1] + assembled[i3 + 2];
          cnt += 3;
        }
      return sum / cnt;
    };
    let worst = 0;
    let at = 0;
    for (let x = 8; x + 16 <= canvasW - 8; x += 8) {
      const a = bandMean(x);
      const b = bandMean(x + 8);
      const rel = Math.abs(a - b) / Math.max(a, b);
      if (rel > worst) { worst = rel; at = x + 8; }
    }
    assert.ok(worst < 0.02, `${seams ? "seams" : "smooth"}: sky flat to 2% (worst step ${(worst * 100).toFixed(2)}% at x≈${at})`);
  }
  frames.forEach((m) => m.delete());
  texture.delete();
});
