// Largest axis-aligned rectangle of covered pixels inside a binary mask — the
// algorithm behind an "Auto Crop" that removes the black wedges a warped
// panorama leaves, instead of keeping the whole bounding box. Classic
// histogram-of-heights + monotonic stack, O(w·h). Pure and DOM-free.

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Largest rectangle containing only truthy mask pixels. `mask` is row-major
 *  w×h, covered = value > threshold. Returns a zero rect when nothing is
 *  covered. */
export function largestInteriorRect(
  mask: ArrayLike<number>,
  w: number,
  h: number,
  threshold = 128,
): Rect {
  const heights = new Int32Array(w);
  let best: Rect = { x: 0, y: 0, w: 0, h: 0 };
  const stack = new Int32Array(w + 1);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++)
      heights[x] = mask[y * w + x] > threshold ? heights[x] + 1 : 0;

    // Largest rectangle in histogram (indices stack, sentinel column at w).
    let top = -1;
    for (let x = 0; x <= w; x++) {
      const cur = x < w ? heights[x] : 0;
      while (top >= 0 && heights[stack[top]] >= cur) {
        const hh = heights[stack[top--]];
        const left = top >= 0 ? stack[top] + 1 : 0;
        const ww = x - left;
        if (hh * ww > best.w * best.h)
          best = { x: left, y: y - hh + 1, w: ww, h: hh };
      }
      stack[++top] = x;
    }
  }
  return best;
}
