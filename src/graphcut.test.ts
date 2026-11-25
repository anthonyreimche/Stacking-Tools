// Graph-cut seam tests — pure typed arrays, no OpenCV. The properties that
// make cuts invisible: route AROUND disagreeing regions (moving subjects),
// hide ALONG strong gradients, and never slice through smooth disagreement
// when a cheaper path exists.

import test from "node:test";
import assert from "node:assert/strict";
import { cutOverlap } from "./graphcut.ts";

function grid(w: number, h: number) {
  return {
    w,
    h,
    contested: new Uint8Array(w * h).fill(1),
    sSeed: new Uint8Array(w * h),
    tSeed: new Uint8Array(w * h),
    diff: new Float32Array(w * h),
    grad: new Float32Array(w * h),
  };
}

test("cut routes around a disagreeing blob instead of through it", () => {
  const w = 64, h = 40;
  const g = grid(w, h);
  for (let y = 0; y < h; y++) {
    g.sSeed[y * w] = 1; // left column: mosaic
    g.tSeed[y * w + w - 1] = 1; // right column: new frame
  }
  // A moving subject: strong disagreement in a central blob.
  const cx = 32, cy = 20, r = 9;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) g.diff[y * w + x] = 60;

  const labels = cutOverlap(g);
  // The whole blob must land on ONE side — a boundary crossing it would pay
  // 60-per-step while routing around is nearly free.
  let inside0 = 0, inside1 = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= (r - 1) ** 2)
        labels[y * w + x] ? inside1++ : inside0++;
  assert.ok(inside0 === 0 || inside1 === 0, `blob single-sourced (${inside0}/${inside1})`);
  // Seeds respected.
  for (let y = 0; y < h; y++) {
    assert.equal(labels[y * w], 0, "left stays mosaic");
    assert.equal(labels[y * w + w - 1], 1, "right goes to the new frame");
  }
});

test("cut hides along a strong gradient line", () => {
  const w = 60, h = 30;
  const g = grid(w, h);
  for (let y = 0; y < h; y++) {
    g.sSeed[y * w] = 1;
    g.tSeed[y * w + w - 1] = 1;
  }
  g.diff.fill(3); // mild uniform disagreement everywhere
  for (let y = 0; y < h; y++) g.grad[y * w + 41] = 220; // an edge at x=41

  const labels = cutOverlap(g);
  // Every row's transition should sit on the masked edge, not mid-sky.
  for (let y = 2; y < h - 2; y++) {
    let t = -1;
    for (let x = 1; x < w; x++)
      if (labels[y * w + x] !== labels[y * w + x - 1]) {
        t = x;
        break;
      }
    assert.ok(t >= 40 && t <= 43, `row ${y} cuts at the gradient (x=${t})`);
  }
});

test("degenerate seeds: containment resolves to the seeded side", () => {
  const w = 16, h = 12;
  const g = grid(w, h);
  for (let y = 0; y < h; y++) g.sSeed[y * w] = 1; // only mosaic seeds
  const keep = cutOverlap(g);
  assert.ok(keep.every((v) => v === 0), "no new-frame seed → mosaic keeps all");

  const g2 = grid(w, h);
  for (let y = 0; y < h; y++) g2.tSeed[y * w + w - 1] = 1; // only new seeds
  const give = cutOverlap(g2);
  let ones = 0;
  for (const v of give) ones += v;
  assert.equal(ones, w * h, "no mosaic seed → new frame takes all");
});

test("large overlaps decimate but still respect seeds and blobs", () => {
  const w = 500, h = 300; // 150k px > MAX_NODES → decimated path
  const g = grid(w, h);
  for (let y = 0; y < h; y++) {
    g.sSeed[y * w] = 1;
    g.tSeed[y * w + w - 1] = 1;
  }
  const cx = 250, cy = 150, r = 60;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) g.diff[y * w + x] = 80;
  const labels = cutOverlap(g);
  let inside0 = 0, inside1 = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= (r - 8) ** 2)
        labels[y * w + x] ? inside1++ : inside0++;
  assert.ok(inside0 === 0 || inside1 === 0, `decimated blob still single-sourced (${inside0}/${inside1})`);
});
