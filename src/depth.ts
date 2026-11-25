// Frame bit depth. Source renders decode to 16UC3 frames (0..65535); the
// algorithms keep their arithmetic on the 0..255 scale, in float wherever the
// precision should survive, so a 16-bit frame enters that scale by 1/257. The
// steps OpenCV only offers at 8 bits (ORB, CLAHE, histogram equalization,
// Debevec calibration) or that only steer the merge (seams, photometric fits,
// motion masks) read an 8-bit proxy, and their transforms, masks and curves are
// applied back to the 16-bit frame.

import type { CV, Mat } from "./cv.ts";

/** Factor that brings a frame's samples onto the pipeline's 0..255 scale:
 *  1/257 for 16-bit (65535 = 255·257), 1 for 8-bit and for float frames,
 *  which already live on that scale. */
export function to255Scale(cv: CV, m: Mat): number {
  return m.depth() === cv.CV_16U ? 1 / 257 : 1;
}

/** The Mat's samples through the typed view of its depth (8U, 16U or 32F). */
export function samplesOf(cv: CV, m: Mat): ArrayLike<number> {
  if (m.depth() === cv.CV_16U) return m.data16U;
  if (m.depth() === cv.CV_32F) return m.data32F;
  return m.data;
}

/** 32-bit float copy on the 0..255 scale, times `gain`. Caller deletes. */
export function toFloat255(cv: CV, m: Mat, gain = 1): Mat {
  const out = new cv.Mat();
  m.convertTo(out, cv.CV_32F, gain * to255Scale(cv, m));
  return out;
}

/** 8-bit copy (rounded, saturated) for the 8-bit-only steps. Caller deletes. */
export function to8BitProxy(cv: CV, m: Mat, gain = 1): Mat {
  const out = new cv.Mat();
  m.convertTo(out, cv.CV_8U, gain * to255Scale(cv, m));
  return out;
}

/** Bytes one pixel of the Mat holds. */
export function bytesPerPixel(cv: CV, m: Mat): number {
  const d = m.depth();
  const bytes = d === cv.CV_8U ? 1 : d === cv.CV_16U ? 2 : d === cv.CV_64F ? 8 : 4;
  return bytes * m.channels();
}

/** Interleaved 16-bit RGB samples as a 16UC3 Mat. Caller deletes. */
export function rgb16ToMat(cv: CV, data: Uint16Array, width: number, height: number): Mat {
  const m = new cv.Mat(height, width, cv.CV_16UC3);
  m.data16U.set(data);
  return m;
}

/** Long-edge cap as fitLongEdge rounds it: the size a frame is worked at. */
export function cappedSize(width: number, height: number, cap: number): { width: number; height: number } {
  const long = Math.max(width, height);
  if (!cap || long <= cap) return { width, height };
  const s = cap / long;
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}

/** Per-output-pixel source footprint along one axis: each output pixel covers
 *  [i·n/m, (i+1)·n/m) of the source, and every source pixel it touches weighs
 *  by the overlap. */
function footprints(n: number, m: number): { first: Int32Array; weights: Float64Array[] } {
  const step = n / m;
  const first = new Int32Array(m);
  const weights: Float64Array[] = [];
  for (let i = 0; i < m; i++) {
    const a = i * step;
    const b = Math.min(n, (i + 1) * step);
    const i0 = Math.floor(a);
    const i1 = Math.max(i0 + 1, Math.ceil(b));
    const w = new Float64Array(i1 - i0);
    for (let k = i0; k < i1; k++) w[k - i0] = (Math.min(b, k + 1) - Math.max(a, k)) / (b - a);
    first[i] = i0;
    weights.push(w);
  }
  return { first, weights };
}

/** Area (box) resampling of interleaved 16-bit RGB, the 16-bit stand-in for
 *  the createImageBitmap resize the 8-bit decode used. Works a row at a time,
 *  so a full-resolution source never needs a float copy of itself. */
export function resampleArea(src: Uint16Array, sw: number, sh: number, dw: number, dh: number): Uint16Array {
  if (sw === dw && sh === dh) return src.slice();
  const fx = footprints(sw, dw);
  const fy = footprints(sh, dh);
  const out = new Uint16Array(dw * dh * 3);
  const cache = new Map<number, Float64Array>();
  const sourceRow = (y: number): Float64Array => {
    const hit = cache.get(y);
    if (hit) return hit;
    const row = new Float64Array(dw * 3);
    const base = y * sw * 3;
    for (let x = 0; x < dw; x++) {
      const w = fx.weights[x];
      let s = base + fx.first[x] * 3;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = 0; k < w.length; k++, s += 3) {
        r += w[k] * src[s];
        g += w[k] * src[s + 1];
        b += w[k] * src[s + 2];
      }
      row[x * 3] = r;
      row[x * 3 + 1] = g;
      row[x * 3 + 2] = b;
    }
    if (cache.size >= 2) cache.delete(cache.keys().next().value!);
    cache.set(y, row);
    return row;
  };
  const acc = new Float64Array(dw * 3);
  for (let y = 0; y < dh; y++) {
    acc.fill(0);
    const w = fy.weights[y];
    for (let k = 0; k < w.length; k++) {
      const row = sourceRow(fy.first[y] + k);
      for (let i = 0; i < acc.length; i++) acc[i] += w[k] * row[i];
    }
    const o = y * dw * 3;
    for (let i = 0; i < acc.length; i++) out[o + i] = Math.min(65535, Math.max(0, Math.round(acc[i])));
  }
  return out;
}
