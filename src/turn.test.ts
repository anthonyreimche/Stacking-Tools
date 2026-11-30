import test from "node:test";
import assert from "node:assert/strict";
import { turnClockwise } from "./turn.ts";

test("turnClockwise stands a sideways canvas upright: its left edge becomes the top", () => {
  // 3 wide × 2 tall, pixel value = its index; one channel triplet per pixel.
  const w = 3;
  const h = 2;
  const src = new Uint16Array(w * h * 3);
  for (let p = 0; p < w * h; p++) src.fill(p, p * 3, p * 3 + 3);
  const { data, width, height } = turnClockwise(src, w, h);
  assert.equal(width, 2);
  assert.equal(height, 3);
  const at = (x: number, y: number) => data[(y * width + x) * 3];
  // Source rows [0 1 2] / [3 4 5] → turned: [3 0] / [4 1] / [5 2].
  assert.deepEqual([at(0, 0), at(1, 0), at(0, 1), at(1, 1), at(0, 2), at(1, 2)], [3, 0, 4, 1, 5, 2]);
});
