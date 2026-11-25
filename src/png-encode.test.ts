// Test-only PNG writer: builds PNGs byte by byte (any filter per row, 8- or
// 16-bit samples, every non-palette colour type) for the decoder and loader
// tests. Not a test file itself; the .test.ts name keeps it out of tsc.

import { deflateSync, crc32 } from "node:zlib";

const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 4: 2, 6: 4 };

function chunk(type: string, data: Uint8Array): Buffer {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, "latin1");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])) >>> 0, 0);
  return Buffer.concat([head, data, crc]);
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/** Encode `samples` (row-major, `channels` per pixel) as a PNG, filtering row
 *  y with filters[y % filters.length]. */
export function encodePng(opts: {
  width: number;
  height: number;
  bitDepth: 8 | 16;
  colourType: number;
  samples: number[];
  filters?: number[];
  interlace?: number;
  idatParts?: number;
}): Uint8Array {
  const { width, height, bitDepth, colourType, samples } = opts;
  const filters = opts.filters ?? [0];
  const bpp = CHANNELS[colourType] * (bitDepth / 8);
  const lineBytes = width * bpp;
  const raw: number[] = [];
  let prev = new Uint8Array(lineBytes);
  const spp = width * CHANNELS[colourType];
  for (let y = 0; y < height; y++) {
    const line = new Uint8Array(lineBytes);
    for (let i = 0; i < spp; i++) {
      const s = samples[y * spp + i];
      if (bitDepth === 16) {
        line[i * 2] = s >> 8;
        line[i * 2 + 1] = s & 0xff;
      } else line[i] = s;
    }
    const f = filters[y % filters.length];
    raw.push(f);
    for (let i = 0; i < lineBytes; i++) {
      const a = i >= bpp ? line[i - bpp] : 0;
      const b = prev[i];
      const c = i >= bpp ? prev[i - bpp] : 0;
      const pred = f === 0 ? 0 : f === 1 ? a : f === 2 ? b : f === 3 ? (a + b) >> 1 : paeth(a, b, c);
      raw.push((line[i] - pred) & 0xff);
    }
    prev = line;
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = bitDepth;
  ihdr[9] = colourType;
  ihdr[12] = opts.interlace ?? 0;
  const z = deflateSync(Buffer.from(raw));
  const parts = opts.idatParts ?? 1;
  const step = Math.ceil(z.length / parts);
  const idats: Buffer[] = [];
  for (let o = 0; o < z.length; o += step) idats.push(chunk("IDAT", z.subarray(o, o + step)));
  return new Uint8Array(
    Buffer.concat([
      Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      chunk("IHDR", ihdr),
      chunk("iCCP", new Uint8Array([0x73, 0x52, 0x47, 0x42, 0, 0, 1, 2, 3])),
      ...idats,
      chunk("IEND", new Uint8Array(0)),
    ]),
  );
}

export function pseudoRandom(n: number, max: number, seed = 7): number[] {
  const out: number[] = [];
  let s = seed;
  for (let i = 0; i < n; i++) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    out.push(s % (max + 1));
  }
  return out;
}
