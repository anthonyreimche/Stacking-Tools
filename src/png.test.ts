// The source-render PNG decoder against PNGs built here byte by byte: every
// filter type, 8- and 16-bit samples, the colour types a render can carry, an
// ancillary chunk to skip and IDAT split across chunks.

import test from "node:test";
import assert from "node:assert/strict";

import { decodePngRows, readPngHeader } from "./png.ts";
import { encodePng, pseudoRandom } from "./png-encode.test.ts";

test("decodes a 16-bit RGB PNG exactly, through every filter type", async () => {
  const width = 13;
  const height = 10;
  const samples = pseudoRandom(width * height * 3, 65535);
  const png = encodePng({ width, height, bitDepth: 16, colourType: 2, samples, filters: [0, 1, 2, 3, 4], idatParts: 3 });
  const out = await decodePngRows(png);
  assert.equal(out.width, width);
  assert.equal(out.height, height);
  assert.equal(out.bitDepth, 16);
  assert.deepEqual(Array.from(out.data), samples);
});

test("widens 8-bit RGBA to 16-bit RGB (×257) and drops alpha", async () => {
  const width = 7;
  const height = 6;
  const rgba = pseudoRandom(width * height * 4, 255, 3);
  const png = encodePng({ width, height, bitDepth: 8, colourType: 6, samples: rgba, filters: [4, 3, 1, 2, 0] });
  const out = await decodePngRows(png);
  assert.equal(out.bitDepth, 8);
  const expected: number[] = [];
  for (let p = 0; p < width * height; p++) for (let c = 0; c < 3; c++) expected.push(rgba[p * 4 + c] * 257);
  assert.deepEqual(Array.from(out.data), expected);
});

test("spreads greyscale (with and without alpha) across RGB", async () => {
  const grey = pseudoRandom(5 * 4, 65535, 11);
  const g16 = await decodePngRows(encodePng({ width: 5, height: 4, bitDepth: 16, colourType: 0, samples: grey, filters: [1, 4] }));
  assert.deepEqual(Array.from(g16.data), grey.flatMap((v) => [v, v, v]));
  const ga = pseudoRandom(5 * 4 * 2, 255, 12);
  const ga8 = await decodePngRows(encodePng({ width: 5, height: 4, bitDepth: 8, colourType: 4, samples: ga, filters: [3] }));
  const expected: number[] = [];
  for (let p = 0; p < 20; p++) expected.push(ga[p * 2] * 257, ga[p * 2] * 257, ga[p * 2] * 257);
  assert.deepEqual(Array.from(ga8.data), expected);
});

test("decodes only the requested rows", async () => {
  const width = 9;
  const height = 12;
  const samples = pseudoRandom(width * height * 3, 65535, 5);
  const png = encodePng({ width, height, bitDepth: 16, colourType: 2, samples, filters: [2, 4, 1, 3] });
  const out = await decodePngRows(png, 4, 7);
  assert.equal(out.data.length, width * 3 * 3);
  assert.deepEqual(Array.from(out.data), samples.slice(4 * width * 3, 7 * width * 3));
});

test("reads the header without decoding", () => {
  const png = encodePng({ width: 31, height: 17, bitDepth: 16, colourType: 2, samples: new Array(31 * 17 * 3).fill(0) });
  assert.deepEqual(readPngHeader(png), { width: 31, height: 17, bitDepth: 16, colourType: 2, interlace: 0 });
});

test("rejects what a render never produces, by name", async () => {
  const interlaced = encodePng({ width: 2, height: 2, bitDepth: 8, colourType: 2, samples: new Array(12).fill(1), interlace: 1 });
  await assert.rejects(decodePngRows(interlaced), /interlaced/i);
  await assert.rejects(decodePngRows(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9])), /not a PNG/i);
  const truncated = encodePng({ width: 16, height: 16, bitDepth: 16, colourType: 2, samples: pseudoRandom(768, 65535) });
  const cut = truncated.slice(0, truncated.length >> 1);
  await assert.rejects(decodePngRows(cut), /truncated|corrupt/i);
});
