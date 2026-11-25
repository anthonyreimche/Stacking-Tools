// Gaussian / Laplacian image pyramids on 32-bit float Mats (any channel count).
// The Burt–Adelson multiresolution decomposition underpins both focus fusion
// (per-level max-contrast selection) and panorama multi-band blending (per-level
// masked blend). Working in float keeps the reconstruction lossless enough that a
// build → collapse round-trip returns the original within a hair.

import type { CV, Mat } from "./cv.ts";
import { freeAll } from "./mem.ts";

/** Levels such that the coarsest band still has a few pixels per side. */
export function pyramidLevels(
  width: number,
  height: number,
  requested = 32,
): number {
  let n = 0;
  let w = width;
  let h = height;
  while (w >= 8 && h >= 8 && n < requested) {
    w = Math.ceil(w / 2);
    h = Math.ceil(h / 2);
    n++;
  }
  return Math.max(1, n);
}

/** Gaussian pyramid g[0..levels], g[0] a fresh 32F copy of `src`. */
export function buildGaussian(cv: CV, src: Mat, levels: number): Mat[] {
  const g: Mat[] = [];
  const base = new cv.Mat();
  if (src.depth() === cv.CV_32F) src.copyTo(base);
  else src.convertTo(base, cv.CV_32F);
  g.push(base);
  for (let i = 0; i < levels; i++) {
    const down = new cv.Mat();
    cv.pyrDown(g[i], down);
    g.push(down);
  }
  return g;
}

/** Laplacian pyramid lap[0..levels]; lap[levels] is the coarse Gaussian residual.
 *  Consumes nothing — the caller owns the returned Mats (see freePyramid). */
export function buildLaplacian(cv: CV, src: Mat, levels: number): Mat[] {
  const g = buildGaussian(cv, src, levels);
  const lap: Mat[] = [];
  for (let i = 0; i < levels; i++) {
    const up = new cv.Mat();
    cv.pyrUp(g[i + 1], up, new cv.Size(g[i].cols, g[i].rows));
    const band = new cv.Mat();
    cv.subtract(g[i], up, band);
    up.delete();
    lap.push(band);
  }
  lap.push(g[levels]); // keep the residual as the top level
  // Free the intermediate Gaussians we no longer need (residual was handed off).
  for (let i = 0; i < levels; i++) g[i].delete();
  return lap;
}

/** Collapse a Laplacian pyramid back to a single 32F image. */
export function collapse(cv: CV, lap: Mat[]): Mat {
  let cur = lap[lap.length - 1].clone();
  for (let i = lap.length - 2; i >= 0; i--) {
    const up = new cv.Mat();
    cv.pyrUp(cur, up, new cv.Size(lap[i].cols, lap[i].rows));
    const next = new cv.Mat();
    cv.add(up, lap[i], next);
    up.delete();
    cur.delete();
    cur = next;
  }
  return cur;
}

export function freePyramid(pyr: Mat[]): void {
  freeAll(...pyr);
}
