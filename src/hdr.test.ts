// HDR merge against a synthetic exposure bracket generated from a linear
// radiance scene: sRGB-encoded 8-bit captures with clipping, shot noise and
// a moving subject — the way real brackets arrive from the develop pipeline.

import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import type { CV, Mat } from "./cv.ts";
import { hdrMerge } from "./hdr.ts";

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

const W = 200;
const H = 140;

/** Linear radiance: a coloured sky gradient with a blown sun, a textured
 *  ground four stops darker. */
function makeRadiance(): Float32Array {
  let seed = 4242;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const low = new Float32Array((W >> 2) * (H >> 2));
  for (let i = 0; i < low.length; i++) low[i] = rnd();
  const rad = new Float32Array(W * H * 3);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 3;
      if (y < 60) {
        const t = y / 60;
        const sun = Math.exp(-((x - 150) ** 2 + (y - 22) ** 2) / 120);
        rad[i] = 4 + 4 * t + 60 * sun;
        rad[i + 1] = 5 + 5 * t + 60 * sun;
        rad[i + 2] = 9 + 3 * t + 55 * sun;
      } else {
        const n = low[(y >> 2) * (W >> 2) + (x >> 2)];
        rad[i] = 0.06 + 0.3 * n;
        rad[i + 1] = 0.08 + 0.32 * n;
        rad[i + 2] = 0.05 + 0.2 * n;
      }
    }
  return rad;
}

const srgb = (v: number) => (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055);

interface Capture {
  mat: Mat;
  seconds: number;
}

/** Expose the scene at `ev` stops from mid, shifted by `shift` px, with an
 *  optional red ball (a physical object: it scales with exposure). */
function capture(rad: Float32Array, ev: number, shift: [number, number], ball: number | null): Capture {
  const gain = Math.pow(2, ev) * 0.09;
  const mat = new cv.Mat(H, W, cv.CV_8UC3);
  const d = mat.data;
  let seed = 77 + Math.round(ev * 10);
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const sx = Math.min(W - 1, Math.max(0, x - shift[0]));
      const sy = Math.min(H - 1, Math.max(0, y - shift[1]));
      const i = (sy * W + sx) * 3;
      const o = (y * W + x) * 3;
      const onBall = ball != null && Math.hypot(sx - ball, sy - 100) < 12;
      for (let ch = 0; ch < 3; ch++) {
        const scene = onBall ? (ch === 0 ? 6 : 0.6) : rad[i + ch];
        let lin = scene * gain;
        lin += (rnd() + rnd() + rnd() - 1.5) * (0.012 * Math.sqrt(Math.max(lin, 0)) + 0.003);
        d[o + ch] = Math.round(255 * srgb(Math.min(1, Math.max(0, lin))));
      }
    }
  return { mat, seconds: Math.pow(2, ev) / 250 };
}

function maxAbsDiff(a: Mat, b: Mat): number {
  const diff = new cv.Mat();
  cv.absdiff(a, b, diff);
  const ch = new cv.MatVector();
  cv.split(diff, ch);
  let worst = 0;
  for (let i = 0; i < ch.size(); i++) worst = Math.max(worst, cv.minMaxLoc(ch.get(i)).maxVal);
  for (let i = 0; i < ch.size(); i++) ch.get(i).delete();
  ch.delete(); diff.delete();
  return worst;
}

function regionMean(m: Mat, x0: number, y0: number, w: number, h: number): number[] {
  const roi = m.roi(new cv.Rect(x0, y0, w, h));
  const s = cv.mean(roi);
  roi.delete();
  return [s[0], s[1], s[2]];
}

function regionStd(m: Mat, x0: number, y0: number, w: number, h: number): number {
  const roi = m.roi(new cv.Rect(x0, y0, w, h));
  const gray = new cv.Mat();
  cv.cvtColor(roi, gray, cv.COLOR_RGB2GRAY);
  const mean = new cv.Mat();
  const std = new cv.Mat();
  cv.meanStdDev(gray, mean, std);
  const v = std.data64F[0];
  roi.delete(); gray.delete(); mean.delete(); std.delete();
  return v;
}

const luma = (rgb: number[]) => 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];

test("the merge does not depend on the bracket's file order", async () => {
  // Cameras write 0 / − / + brackets; sorted by exposure the middle frame is
  // the reference and neighbours are one step apart. Both orders must yield
  // the same image, whether the exposure comes from EXIF or from the pixels.
  const rad = makeRadiance();
  const shots = [
    capture(rad, -2, [3, -2], null),
    capture(rad, 0, [0, 0], null),
    capture(rad, 2, [-4, 3], null),
  ];
  const cameraOrder = [1, 0, 2];
  const merge = (order: number[], withTimes: boolean) =>
    hdrMerge(cv, order.map((k) => shots[k].mat), {
      align: true,
      method: "fusion",
      tonemap: "reinhard",
      exposureTimes: withTimes ? order.map((k) => shots[k].seconds) : undefined,
    });
  const sorted = await merge([0, 1, 2], true);
  const camera = await merge(cameraOrder, true);
  assert.ok(maxAbsDiff(sorted, camera) < 1e-3, "EXIF-sorted: identical result regardless of file order");
  const sortedNoExif = await merge([0, 1, 2], false);
  const cameraNoExif = await merge(cameraOrder, false);
  assert.ok(maxAbsDiff(sortedNoExif, cameraNoExif) < 1e-3, "luma-sorted: identical result regardless of file order");
  [sorted, camera, sortedNoExif, cameraNoExif].forEach((m) => m.delete());
  shots.forEach((s) => s.mat.delete());
});

test("exposure fusion favours the well-exposed frame over a near-clipped one", async () => {
  // The sky is nearly blown in the bright frame and sits mid-tone in the dark
  // one: the fusion must land near the mid-tone rendition, not average the
  // two (the OpenCV default drops the well-exposedness weight entirely).
  const rad = makeRadiance();
  const dark = capture(rad, -1.5, [0, 0], null);
  const bright = capture(rad, 0.5, [0, 0], null);
  const skyDark = luma(regionMean(dark.mat, 20, 5, 60, 20));
  const skyBright = luma(regionMean(bright.mat, 20, 5, 60, 20));
  assert.ok(skyBright > 215 && skyBright < 250 && skyDark > 90 && skyDark < 170, `bracket as intended (${skyDark.toFixed(0)} / ${skyBright.toFixed(0)})`);
  const out = await hdrMerge(cv, [dark.mat, bright.mat], { align: false, method: "fusion", tonemap: "reinhard" });
  const fused = luma(regionMean(out, 20, 5, 60, 20));
  assert.ok(fused < (skyDark + skyBright) / 2 - 15, `fused sky ${fused.toFixed(0)} leans on the well-exposed frame (mid ${((skyDark + skyBright) / 2).toFixed(0)})`);
  out.delete(); dark.mat.delete(); bright.mat.delete();
});

test("deghosted regions carry no more noise than the reference exposure", async () => {
  // A red ball moves between shots. With deghosting on, the replaced regions
  // are reference content re-exposed for each frame; the mapping must be
  // smooth — a staircase in the 8-bit exposure LUT speckles them.
  const rad = makeRadiance();
  const clean = [capture(rad, -2, [0, 0], null), capture(rad, 0, [0, 0], null), capture(rad, 2, [0, 0], null)];
  const moving = [capture(rad, -2, [0, 0], 60), capture(rad, 0, [0, 0], 100), capture(rad, 2, [0, 0], 140)];
  const opts = { align: false, method: "fusion" as const, tonemap: "reinhard" as const };
  const baseline = await hdrMerge(cv, clean.map((c) => c.mat), opts);
  const deghosted = await hdrMerge(cv, moving.map((c) => c.mat), { ...opts, deghost: "high" });
  // Where the −2 EV frame's ball was (x≈60), the result is reference content
  // in every frame that saw the ball elsewhere.
  const region = { x: 50, y: 90, w: 20, h: 20 };
  const stdBase = regionStd(baseline, region.x, region.y, region.w, region.h);
  const stdDg = regionStd(deghosted, region.x, region.y, region.w, region.h);
  const diff = maxAbsDiff(baseline, deghosted);
  assert.ok(diff > 20, "the ball did move (something to deghost)");
  assert.ok(stdDg < stdBase * 1.35, `replaced region texture ${stdDg.toFixed(2)} ≈ baseline ${stdBase.toFixed(2)}`);
  // And the ball is gone from where it stood in the non-reference frames.
  const ballRed = regionMean(deghosted, 52, 92, 16, 16);
  const baseRed = regionMean(baseline, 52, 92, 16, 16);
  assert.ok(Math.abs(ballRed[0] - ballRed[1] - (baseRed[0] - baseRed[1])) < 25, `no red ghost at the dark frame's ball position (${(ballRed[0] - ballRed[1]).toFixed(0)} vs ${(baseRed[0] - baseRed[1]).toFixed(0)})`);
  baseline.delete(); deghosted.delete();
  [...clean, ...moving].forEach((c) => c.mat.delete());
});

test("radiance HDR keeps its colour when a light source moves between exposures", async () => {
  // A saturated red lamp of constant brightness (a display, a tail light)
  // seen at a different spot in every exposure contradicts the exposure model
  // wherever it lands. With a few dozen calibration samples that is enough
  // leverage to bend one channel's response and tint the whole image — the
  // response must be recovered robustly instead.
  const rad = makeRadiance();
  const shots = [capture(rad, -2, [0, 0], null), capture(rad, 0, [0, 0], null), capture(rad, 2, [0, 0], null)];
  shots.forEach((s, k) => {
    const d = s.mat.data;
    const cx = 40 + 40 * k;
    for (let y = 80; y < 120; y++)
      for (let x = cx - 20; x < cx + 20; x++) {
        if (Math.hypot(x - cx, y - 100) > 20) continue;
        const i = (y * W + x) * 3;
        d[i] = 235; d[i + 1] = 40; d[i + 2] = 30;
      }
  });
  const out = await hdrMerge(cv, shots.map((s) => s.mat), {
    align: false,
    method: "radiance",
    tonemap: "reinhard",
    exposureTimes: shots.map((s) => s.seconds),
  });
  const o8 = new cv.Mat();
  out.convertTo(o8, cv.CV_8UC3);
  const skyMid = regionMean(shots[1].mat, 80, 30, 60, 20);
  const skyOut = regionMean(o8, 80, 30, 60, 20);
  const ratioMid = skyMid[2] / skyMid[0];
  const ratioOut = skyOut[2] / skyOut[0];
  assert.ok(ratioOut > 1 + 0.6 * (ratioMid - 1), `sky stays blue despite the lamp (B/R ${ratioOut.toFixed(2)} vs mid-frame ${ratioMid.toFixed(2)})`);
  const ground = regionMean(o8, 60, 124, 120, 14); // below the lamp's path
  assert.ok(ground[1] >= ground[0] * 0.95, `ground stays green-grey, not red (R ${ground[0].toFixed(0)} G ${ground[1].toFixed(0)})`);
  out.delete(); o8.delete(); shots.forEach((s) => s.mat.delete());
});

test("radiance HDR renders bright, colour-true and with the blown sun white", async () => {
  const rad = makeRadiance();
  const shots = [capture(rad, -2, [0, 0], null), capture(rad, 0, [0, 0], null), capture(rad, 2, [0, 0], null)];
  const out = await hdrMerge(cv, shots.map((s) => s.mat), {
    align: false,
    method: "radiance",
    tonemap: "reinhard",
    exposureTimes: shots.map((s) => s.seconds),
  });
  const o8 = new cv.Mat();
  out.convertTo(o8, cv.CV_8UC3);
  const overall = luma([cv.mean(o8)[0], cv.mean(o8)[1], cv.mean(o8)[2]]);
  assert.ok(overall > 60 && overall < 170, `display-ready brightness (mean ${overall.toFixed(0)})`);
  // Sky hue: the scene sky is blue (B/R ≈ 1.6 in linear light); the mid
  // exposure renders it bluish and the tone-mapped result must keep that.
  const skyMid = regionMean(shots[1].mat, 10, 30, 60, 20);
  const skyOut = regionMean(o8, 10, 30, 60, 20);
  const ratioMid = skyMid[2] / skyMid[0];
  const ratioOut = skyOut[2] / skyOut[0];
  assert.ok(ratioOut > 1 + 0.6 * (ratioMid - 1), `sky stays blue (B/R ${ratioOut.toFixed(2)} vs mid-frame ${ratioMid.toFixed(2)})`);
  // The sun's core clips in every frame; it must render as the brightest
  // thing in the image, not a grey hole.
  const core = luma(regionMean(o8, 146, 18, 8, 8));
  const ring = luma(regionMean(o8, 130, 40, 12, 8));
  assert.ok(core > 240 && core > ring, `sun core white (${core.toFixed(0)} vs surroundings ${ring.toFixed(0)})`);
  out.delete(); o8.delete(); shots.forEach((s) => s.mat.delete());
});

test("radiance falls back to fusion when the frames share one shutter speed", async () => {
  // Equal times give Debevec no exposure ladder to calibrate against: it runs
  // for minutes and recovers nothing a fusion wouldn't.
  const rad = makeRadiance();
  const a = capture(rad, 0, [0, 0], null);
  const b = capture(rad, 0, [2, 1], null);
  const steps: string[] = [];
  const opts = { align: false, tonemap: "reinhard" as const, exposureTimes: [a.seconds, b.seconds] };
  const out = await hdrMerge(cv, [a.mat, b.mat], { ...opts, method: "radiance", onProgress: (_f, msg) => void steps.push(msg) });
  assert.ok(steps.includes("Fusing exposures…"), steps.join(" | "));
  assert.ok(!steps.includes("Recovering radiance…"), steps.join(" | "));
  const fused = await hdrMerge(cv, [a.mat, b.mat], { ...opts, method: "fusion" });
  assert.ok(maxAbsDiff(out, fused) < 1e-3, "same image as a fusion");
  out.delete(); fused.delete(); a.mat.delete(); b.mat.delete();
});
