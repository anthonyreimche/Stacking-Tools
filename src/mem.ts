// OpenCV.js Mats live in the wasm heap and must be .delete()d by hand — a leak
// here grows memory fast at full-res. Scope tracks the temporaries created inside
// a block and frees them together, so the pipelines can allocate freely and clean
// up in one call (mirrors a C++ scope / RAII).

import type { CV, Mat } from "./cv.ts";

export class Scope {
  private mats: Mat[] = [];

  /** Track a Mat for cleanup and return it (so it reads inline). */
  t<T extends Mat>(m: T): T {
    this.mats.push(m);
    return m;
  }

  /** Allocate a fresh tracked Mat. */
  mat(cv: CV): Mat {
    return this.t(new cv.Mat());
  }

  /** Stop tracking `m` (e.g. it's being returned as a result). */
  keep<T extends Mat>(m: T): T {
    const i = this.mats.indexOf(m);
    if (i >= 0) this.mats.splice(i, 1);
    return m;
  }

  /** Delete everything still tracked. Safe to call more than once. */
  done(): void {
    for (const m of this.mats) {
      try {
        if (!m.isDeleted()) m.delete();
      } catch {
        /* already gone */
      }
    }
    this.mats = [];
  }
}

/** TRUE deep copy. This build's Mat.clone() is SHALLOW — the clone shares the
 *  original's buffer, so a write through either (setTo, copyTo-into, ROI
 *  edits, data[] stores) silently corrupts the other. copyTo allocates a fresh
 *  buffer. Use this wherever a copy will be MUTATED or must outlive heavy
 *  source mats; read-only clones of soon-freed mats may stay clone(). */
export function deepClone(cv: CV, m: Mat): Mat {
  const out = new cv.Mat();
  m.copyTo(out);
  return out;
}

/** Delete a list of Mats, tolerating nulls and double-frees. */
export function freeAll(...mats: (Mat | null | undefined)[]): void {
  for (const m of mats) {
    try {
      if (m && !m.isDeleted()) m.delete();
    } catch {
      /* already gone */
    }
  }
}
