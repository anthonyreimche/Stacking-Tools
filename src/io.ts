// Pixel I/O between blobs and OpenCV Mats, plus final output encoding.
//
// Decode path:  16-bit PNG render → png.ts (inflate + unfilter) → area resample
// → 16UC3 Mat. No canvas: a canvas decode would quantize the render to 8 bits.
// (OpenCV.js in this build has no imdecode/imencode, so canvas still does the
//  codec work for 8-bit output; 16-bit TIFF is written by src/tiff.ts.)
//
// Pipelines produce a "hero" Mat in 0..255 range — 32FC3 when the algorithm works
// in float (focus fusion, exposure fusion) so 16-bit output keeps the extra bits,
// or 8UC3 otherwise. encodeOutput quantizes that to the requested format.

import type { CV, Mat } from "./cv";
import { encodeTiffBlob } from "./tiff.ts";
import { decodePngRows, readPngHeader } from "./png.ts";
import { cappedSize, resampleArea, rgb16ToMat } from "./depth.ts";

export type OutputFormat = "tiff16" | "png" | "jpeg";

export const OUTPUT_EXT: Record<OutputFormat, string> = {
  tiff16: "tif",
  png: "png",
  jpeg: "jpg",
};

export const OUTPUT_MIME: Record<OutputFormat, string> = {
  tiff16: "image/tiff",
  png: "image/png",
  jpeg: "image/jpeg",
};

/** Decode rows [sy, sy+sh) of a source render, resampled to outW×outH, as a
 *  16UC3 Mat. Only the band's rows are inflated past, and the resample runs
 *  outside the wasm heap, so only the working-size band ever reaches it. */
export async function decodeSourceRegion(
  cv: CV,
  blob: Blob,
  sy: number,
  sh: number,
  outW: number,
  outH: number,
): Promise<Mat> {
  const rows = await decodePngRows(new Uint8Array(await blob.arrayBuffer()), sy, sy + sh);
  const h = rows.data.length / (rows.width * 3);
  const data =
    rows.width === outW && h === outH ? rows.data : resampleArea(rows.data, rows.width, h, outW, outH);
  return rgb16ToMat(cv, data, outW, outH);
}

/** Decode a whole source render to a 16UC3 Mat, its long edge capped at `cap`
 *  (0 = full size). */
export async function loadFrame16(cv: CV, blob: Blob, cap: number): Promise<Mat> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const { width, height } = readPngHeader(bytes);
  const out = cappedSize(width, height, cap);
  const rows = await decodePngRows(bytes);
  const data =
    out.width === width && out.height === height
      ? rows.data
      : resampleArea(rows.data, width, height, out.width, out.height);
  return rgb16ToMat(cv, data, out.width, out.height);
}

/** Downscale a Mat so its long edge is at most `maxLong`; returns the same Mat
 *  (untouched) and scale 1 when it already fits. Scale is out/in. */
export function fitLongEdge(
  cv: CV,
  mat: Mat,
  maxLong: number,
): { mat: Mat; scale: number; owned: boolean } {
  const long = Math.max(mat.rows, mat.cols);
  if (!maxLong || long <= maxLong) return { mat, scale: 1, owned: false };
  const scale = maxLong / long;
  const dst = new cv.Mat();
  const size = new cv.Size(
    Math.max(1, Math.round(mat.cols * scale)),
    Math.max(1, Math.round(mat.rows * scale)),
  );
  cv.resize(mat, dst, size, 0, 0, cv.INTER_AREA);
  return { mat: dst, scale, owned: true };
}

/** Convert any Mat to an 8UC4 RGBA Mat (for canvas encode / display). */
function toRGBA8(cv: CV, mat: Mat): Mat {
  let src = mat;
  let tmp: Mat | null = null;
  if (mat.depth() !== cv.CV_8U) {
    tmp = new cv.Mat();
    mat.convertTo(tmp, cv.CV_8U); // saturating round
    src = tmp;
  }
  const rgba = new cv.Mat();
  const ch = src.channels();
  if (ch === 4) {
    src.copyTo(rgba);
  } else if (ch === 3) {
    cv.cvtColor(src, rgba, cv.COLOR_RGB2RGBA);
  } else {
    const rgb = new cv.Mat();
    cv.cvtColor(src, rgb, cv.COLOR_GRAY2RGB);
    cv.cvtColor(rgb, rgba, cv.COLOR_RGB2RGBA);
    rgb.delete();
  }
  tmp?.delete();
  return rgba;
}

/** Copy a Mat into a fresh RGBA ImageData (no shared wasm-heap view). */
export function matToImageData(cv: CV, mat: Mat): ImageData {
  const rgba = toRGBA8(cv, mat);
  try {
    return new ImageData(
      new Uint8ClampedArray(rgba.data),
      rgba.cols,
      rgba.rows,
    );
  } finally {
    rgba.delete();
  }
}

/** Interleaved 16-bit RGB samples for the TIFF writer. */
export function matToRGB16(
  cv: CV,
  mat: Mat,
): { data: Uint16Array; width: number; height: number } {
  // Drop alpha if present, then scale 0..255 → 0..65535 (255*257 = 65535).
  let rgb = mat;
  let tmp: Mat | null = null;
  if (mat.channels() === 4) {
    tmp = new cv.Mat();
    cv.cvtColor(mat, tmp, cv.COLOR_RGBA2RGB);
    rgb = tmp;
  }
  const u16 = new cv.Mat();
  rgb.convertTo(u16, cv.CV_16UC3, 257.0);
  const out = new Uint16Array(u16.data16U); // copy out of the wasm heap
  const width = u16.cols;
  const height = u16.rows;
  u16.delete();
  tmp?.delete();
  return { data: out, width, height };
}

async function imageDataToBlob(
  img: ImageData,
  type: string,
  quality: number,
): Promise<Blob> {
  const canvas = new OffscreenCanvas(img.width, img.height);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas unavailable for encode");
  ctx.putImageData(img, 0, 0);
  return canvas.convertToBlob({ type, quality });
}

/** Encode the hero Mat to the chosen output format. */
export async function encodeOutput(
  cv: CV,
  mat: Mat,
  format: OutputFormat,
  quality = 0.92,
): Promise<Blob> {
  if (format === "tiff16") {
    const { data, width, height } = matToRGB16(cv, mat);
    return encodeTiffBlob({ data, width, height, bitsPerSample: 16 });
  }
  const img = matToImageData(cv, mat);
  return imageDataToBlob(img, OUTPUT_MIME[format], quality);
}

/** Build a small JPEG thumbnail blob (long edge `maxSize`) for the grid record. */
export async function makeThumbnailBlob(
  cv: CV,
  mat: Mat,
  maxSize = 768,
): Promise<Blob> {
  const { mat: small, owned } = fitLongEdge(cv, mat, maxSize);
  try {
    const img = matToImageData(cv, small);
    return imageDataToBlob(img, "image/jpeg", 0.82);
  } finally {
    if (owned) small.delete();
  }
}
