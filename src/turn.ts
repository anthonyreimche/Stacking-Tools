// A canvas stitched sideways (a row tilted floor to ceiling is stitched as a
// row across, see sweepAcross) is turned upright before it is encoded.

/** Turn interleaved 16-bit RGB a quarter clockwise: the left edge becomes
 *  the top. */
export function turnClockwise(
  rgb16: Uint16Array,
  width: number,
  height: number,
): { data: Uint16Array; width: number; height: number } {
  const out = new Uint16Array(rgb16.length);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const from = (y * width + x) * 3;
      const to = (x * height + (height - 1 - y)) * 3;
      out[to] = rgb16[from];
      out[to + 1] = rgb16[from + 1];
      out[to + 2] = rgb16[from + 2];
    }
  return { data: out, width: height, height: width };
}
