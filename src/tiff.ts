// Minimal baseline-TIFF writer for 8- or 16-bit RGB. Uncompressed, single strip,
// chunky (interleaved) samples, little-endian ("II") — the plainest possible
// TIFF, which SafeLight's utif2-based decoder reads without fuss.
//
// The pixel region is filled with a direct typed-array copy rather than per-sample
// DataView writes. That's only correct because the host (Electron on x86/ARM) is
// little-endian, matching the "II" byte order we emit — a safe assumption for a
// desktop app, and the reason we don't offer a big-endian variant.

export type TiffBitDepth = 8 | 16;

export interface TiffInput {
  /** Interleaved RGB samples, row-major, top-left origin. Length = w*h*3.
   *  Uint8Array for 8-bit, Uint16Array for 16-bit. */
  data: Uint8Array | Uint16Array;
  width: number;
  height: number;
  bitsPerSample: TiffBitDepth;
}

// TIFF field types.
const T_SHORT = 3;
const T_LONG = 4;
const T_RATIONAL = 5;

interface Entry {
  tag: number;
  type: number;
  count: number;
  /** Inline value (count fits in 4 bytes) or an out-of-line byte offset. */
  value: number;
}

/** Encode interleaved RGB pixels to a baseline TIFF ArrayBuffer. */
export function encodeTiffRGB(input: TiffInput): ArrayBuffer {
  const { width: w, height: h, bitsPerSample: bps } = input;
  if (w <= 0 || h <= 0) throw new Error("TIFF: non-positive dimensions");
  const expected = w * h * 3;
  if (input.data.length !== expected)
    throw new Error(
      `TIFF: data length ${input.data.length} != expected ${expected}`,
    );

  const bytesPerSample = bps / 8;
  const pixelBytes = expected * bytesPerSample;

  // 13 IFD entries (baseline RGB + resolution + sample format).
  const NUM_ENTRIES = 13;
  const headerSize = 8;
  const ifdSize = 2 + NUM_ENTRIES * 12 + 4;
  const ifdOffset = headerSize; // 8

  // Out-of-line blocks laid out immediately after the IFD.
  let cursor = ifdOffset + ifdSize;
  const bitsPerSampleOff = cursor; cursor += 3 * 2; // 3 shorts
  const sampleFormatOff = cursor; cursor += 3 * 2;  // 3 shorts
  const xResOff = cursor; cursor += 8;              // rational
  const yResOff = cursor; cursor += 8;              // rational
  if (cursor % 2 === 1) cursor += 1;                // word-align pixel data
  const pixelOffset = cursor;

  const total = pixelOffset + pixelBytes;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);

  // Header (little-endian).
  dv.setUint16(0, 0x4949, true); // "II"
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);

  const entries: Entry[] = [
    { tag: 256, type: T_LONG, count: 1, value: w },              // ImageWidth
    { tag: 257, type: T_LONG, count: 1, value: h },              // ImageLength
    { tag: 258, type: T_SHORT, count: 3, value: bitsPerSampleOff }, // BitsPerSample
    { tag: 259, type: T_SHORT, count: 1, value: 1 },             // Compression = none
    { tag: 262, type: T_SHORT, count: 1, value: 2 },             // Photometric = RGB
    { tag: 273, type: T_LONG, count: 1, value: pixelOffset },    // StripOffsets
    { tag: 277, type: T_SHORT, count: 1, value: 3 },             // SamplesPerPixel
    { tag: 278, type: T_LONG, count: 1, value: h },              // RowsPerStrip
    { tag: 279, type: T_LONG, count: 1, value: pixelBytes },     // StripByteCounts
    { tag: 282, type: T_RATIONAL, count: 1, value: xResOff },    // XResolution
    { tag: 283, type: T_RATIONAL, count: 1, value: yResOff },    // YResolution
    { tag: 296, type: T_SHORT, count: 1, value: 2 },             // ResolutionUnit = inch
    { tag: 339, type: T_SHORT, count: 3, value: sampleFormatOff }, // SampleFormat = uint
  ];
  // IFD entries must be ordered by ascending tag (they already are).

  dv.setUint16(ifdOffset, NUM_ENTRIES, true);
  let p = ifdOffset + 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true);
    dv.setUint16(p + 2, e.type, true);
    dv.setUint32(p + 4, e.count, true);
    // Inline SHORT/LONG values are left-justified; for little-endian that means
    // writing the value at the start of the 4-byte field.
    if (e.type === T_SHORT && e.count === 1) dv.setUint16(p + 8, e.value, true);
    else dv.setUint32(p + 8, e.value, true);
    p += 12;
  }
  dv.setUint32(p, 0, true); // next-IFD offset = 0

  // Out-of-line arrays.
  for (let i = 0; i < 3; i++) dv.setUint16(bitsPerSampleOff + i * 2, bps, true);
  for (let i = 0; i < 3; i++) dv.setUint16(sampleFormatOff + i * 2, 1, true); // 1 = unsigned int
  dv.setUint32(xResOff, 72, true); dv.setUint32(xResOff + 4, 1, true);
  dv.setUint32(yResOff, 72, true); dv.setUint32(yResOff + 4, 1, true);

  // Pixels (direct copy; little-endian host matches the file's byte order).
  if (bps === 16) new Uint16Array(buf, pixelOffset, expected).set(input.data as Uint16Array);
  else new Uint8Array(buf, pixelOffset, expected).set(input.data as Uint8Array);

  return buf;
}

/** Convenience: encode straight to a TIFF Blob. */
export function encodeTiffBlob(input: TiffInput): Blob {
  return new Blob([encodeTiffRGB(input)], { type: "image/tiff" });
}
