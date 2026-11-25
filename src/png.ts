// PNG decoding for the source renders. api.export.renderPhotos hands back 16-bit
// RGB PNGs (8-bit RGBA where the device can't render 16 bits), and a canvas or
// createImageBitmap decode would quantize them to 8 bits, so the container is
// read here: IDAT inflated through DecompressionStream, scanlines unfiltered one
// at a time, samples widened to 16-bit RGB. DOM-free, so it runs in the worker
// and under Node's test runner alike.

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

/** Samples per pixel by colour type: grey, RGB, grey + alpha, RGBA. Palette
 *  (3) never comes out of a render. */
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 4: 2, 6: 4 };

export interface PngHeader {
  width: number;
  height: number;
  bitDepth: number;
  colourType: number;
  interlace: number;
}

export interface DecodedRows {
  width: number;
  height: number;
  /** Bits per sample in the file; the samples below are 16-bit either way. */
  bitDepth: number;
  /** Interleaved RGB, 0..65535, for the decoded rows only. */
  data: Uint16Array;
}

const fourCC = (b: Uint8Array, o: number): string =>
  String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);

function readChunks(bytes: Uint8Array): { header: PngHeader; idat: Uint8Array[] } {
  if (bytes.length < 8 || SIGNATURE.some((v, i) => bytes[i] !== v))
    throw new Error("The source render is not a PNG.");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let header: PngHeader | null = null;
  const idat: Uint8Array[] = [];
  for (let o = 8; o + 8 <= bytes.length; ) {
    const length = view.getUint32(o);
    const type = fourCC(bytes, o + 4);
    const start = o + 8;
    const end = Math.min(bytes.length, start + length);
    if (type === "IHDR") {
      header = {
        width: view.getUint32(start),
        height: view.getUint32(start + 4),
        bitDepth: bytes[start + 8],
        colourType: bytes[start + 9],
        interlace: bytes[start + 12],
      };
    } else if (type === "IDAT") idat.push(bytes.subarray(start, end));
    else if (type === "IEND") break;
    o = start + length + 4;
  }
  if (!header) throw new Error("Corrupt PNG: no IHDR chunk.");
  return { header, idat };
}

/** The image header, without inflating any pixel data. */
export function readPngHeader(bytes: Uint8Array): PngHeader {
  return readChunks(bytes).header;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/** Undo one scanline's filter in place (PNG spec §9). Byte arithmetic wraps
 *  mod 256 by itself in a Uint8Array store. */
function unfilter(type: number, cur: Uint8Array, prev: Uint8Array, bpp: number): void {
  const n = cur.length;
  switch (type) {
    case 0:
      return;
    case 1:
      for (let i = bpp; i < n; i++) cur[i] += cur[i - bpp];
      return;
    case 2:
      for (let i = 0; i < n; i++) cur[i] += prev[i];
      return;
    case 3:
      for (let i = 0; i < bpp; i++) cur[i] += prev[i] >> 1;
      for (let i = bpp; i < n; i++) cur[i] += (cur[i - bpp] + prev[i]) >> 1;
      return;
    case 4:
      for (let i = 0; i < bpp; i++) cur[i] += prev[i];
      for (let i = bpp; i < n; i++) cur[i] += paeth(cur[i - bpp], prev[i], prev[i - bpp]);
      return;
    default:
      throw new Error(`Corrupt PNG: unknown scanline filter ${type}.`);
  }
}

/** Widen one unfiltered scanline to 16-bit RGB at `out[o..]`. */
function widen(line: Uint8Array, header: PngHeader, out: Uint16Array, o: number): void {
  const ch = CHANNELS[header.colourType];
  const grey = ch < 3;
  const sixteen = header.bitDepth === 16;
  for (let x = 0; x < header.width; x++) {
    const s = x * ch;
    for (let c = 0; c < 3; c++) {
      const k = grey ? s : s + c;
      out[o++] = sixteen ? (line[k * 2] << 8) | line[k * 2 + 1] : line[k] * 257;
    }
  }
}

/** Decode rows [y0, y1) of a PNG to 16-bit RGB. Inflation stops after row
 *  y1 − 1, so a band near the top of a large render costs only its share. */
export async function decodePngRows(bytes: Uint8Array, y0 = 0, y1?: number): Promise<DecodedRows> {
  const { header, idat } = readChunks(bytes);
  const { width, height, bitDepth, colourType, interlace } = header;
  if (interlace !== 0) throw new Error("Unsupported PNG: interlaced source renders can't be read.");
  if (!(colourType in CHANNELS)) throw new Error(`Unsupported PNG: colour type ${colourType}.`);
  if (bitDepth !== 8 && bitDepth !== 16) throw new Error(`Unsupported PNG: ${bitDepth}-bit samples.`);
  const end = Math.min(height, y1 ?? height);
  const start = Math.max(0, Math.min(y0, end));

  const bpp = CHANNELS[colourType] * (bitDepth / 8);
  const line = new Uint8Array(1 + width * bpp); // filter byte + scanline
  const cur = line.subarray(1);
  const prev = new Uint8Array(width * bpp);
  const data = new Uint16Array((end - start) * width * 3);

  const reader = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const part of idat) controller.enqueue(part);
      controller.close();
    },
  })
    .pipeThrough(new DecompressionStream("deflate"))
    .getReader();

  let y = 0;
  let filled = 0;
  try {
    while (y < end) {
      const { done, value } = await reader.read();
      if (done) break;
      for (let off = 0; off < value.length && y < end; ) {
        const take = Math.min(line.length - filled, value.length - off);
        line.set(value.subarray(off, off + take), filled);
        filled += take;
        off += take;
        if (filled < line.length) continue;
        unfilter(line[0], cur, prev, bpp);
        if (y >= start) widen(cur, header, data, (y - start) * width * 3);
        prev.set(cur);
        filled = 0;
        y++;
      }
    }
  } catch (err) {
    if (err instanceof Error && /Corrupt PNG/.test(err.message)) throw err;
    throw new Error("Corrupt PNG: the image data doesn't inflate.");
  } finally {
    reader.cancel().catch(() => undefined);
  }
  if (y < end) throw new Error("Corrupt PNG: the image data is truncated.");
  return { width, height, bitDepth, data };
}
