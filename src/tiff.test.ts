// Structural round-trip test for the TIFF writer. Runs under
// `node --experimental-strip-types --test`. We re-parse the bytes we wrote and
// assert the header, a few key IFD tags, and the pixel payload — enough to catch
// offset/endianness regressions without pulling in a TIFF decoder dependency.

import test from "node:test";
import assert from "node:assert/strict";
import { encodeTiffRGB } from "./tiff.ts";

function readIFD(dv: DataView) {
  assert.equal(dv.getUint16(0, true), 0x4949, "little-endian magic");
  assert.equal(dv.getUint16(2, true), 42, "TIFF version 42");
  const ifd = dv.getUint32(4, true);
  const n = dv.getUint16(ifd, true);
  const tags = new Map<number, { type: number; count: number; value: number }>();
  for (let i = 0; i < n; i++) {
    const p = ifd + 2 + i * 12;
    const tag = dv.getUint16(p, true);
    const type = dv.getUint16(p + 2, true);
    const count = dv.getUint32(p + 4, true);
    const value = type === 3 && count === 1 ? dv.getUint16(p + 8, true) : dv.getUint32(p + 8, true);
    tags.set(tag, { type, count, value });
  }
  return { ifd, n, tags };
}

test("16-bit RGB TIFF: header + tags + pixels round-trip", () => {
  const w = 2, h = 2;
  const data = new Uint16Array([
    0, 0, 0, 65535, 65535, 65535,
    1000, 2000, 3000, 40000, 50000, 60000,
  ]);
  const buf = encodeTiffRGB({ data, width: w, height: h, bitsPerSample: 16 });
  const dv = new DataView(buf);
  const { tags } = readIFD(dv);

  assert.equal(tags.get(256)!.value, w, "ImageWidth");
  assert.equal(tags.get(257)!.value, h, "ImageLength");
  assert.equal(tags.get(259)!.value, 1, "Compression = none");
  assert.equal(tags.get(262)!.value, 2, "Photometric = RGB");
  assert.equal(tags.get(277)!.value, 3, "SamplesPerPixel = 3");
  assert.equal(tags.get(279)!.value, w * h * 3 * 2, "StripByteCounts");

  // BitsPerSample is an out-of-line array of three 16s.
  const bpsOff = tags.get(258)!.value;
  for (let i = 0; i < 3; i++) assert.equal(dv.getUint16(bpsOff + i * 2, true), 16);

  // Pixels at StripOffsets.
  const off = tags.get(273)!.value;
  const out = new Uint16Array(buf, off, w * h * 3);
  assert.deepEqual(Array.from(out), Array.from(data), "pixel payload");
});

test("8-bit RGB TIFF: pixels round-trip", () => {
  const w = 3, h = 1;
  const data = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80, 90]);
  const buf = encodeTiffRGB({ data, width: w, height: h, bitsPerSample: 8 });
  const dv = new DataView(buf);
  const { tags } = readIFD(dv);
  assert.equal(tags.get(279)!.value, w * h * 3, "StripByteCounts (8-bit)");
  const off = tags.get(273)!.value;
  const out = new Uint8Array(buf, off, w * h * 3);
  assert.deepEqual(Array.from(out), Array.from(data));
});

test("rejects mismatched data length", () => {
  assert.throws(() =>
    encodeTiffRGB({ data: new Uint8Array(5), width: 2, height: 2, bitsPerSample: 8 }),
  );
});
