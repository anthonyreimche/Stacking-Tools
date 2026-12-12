// Orchestration: turn a set of rendered source blobs into one merged output blob.
// Decodes each 16-bit source render to a 16UC3 Mat (honoring the working-
// resolution cap), runs the chosen algorithm, and encodes the hero result to the
// requested format.
//
// This module runs INSIDE the worker (see worker.ts) — OpenCV must live off the
// main thread because Embind generates its invokers with new Function(), which the
// renderer CSP forbids; the worker context has no CSP of its own. Everything here
// is worker-safe (DecompressionStream, OffscreenCanvas and ImageData all exist in
// workers), and StackInput carries only structured-cloneable fields. The catalogue
// side (writing the file, adding the record) stays on the main thread in
// catalog-out.ts.

import type { CV, Mat } from "./cv.ts";
import {
  loadFrame16,
  encodeOutput,
  makeThumbnailBlob,
  type OutputFormat,
} from "./io.ts";
import { focusStack } from "./focus.ts";
import { hdrMerge } from "./hdr.ts";
import { stitchPanorama } from "./pano.ts";
import { stitchCylindrical, type CylFrameSource } from "./pano-cyl.ts";
import {
  preflightMemory,
  resolveProjection,
  WASM_BUDGET_BYTES,
  FEATURE_COUNTS,
  type StackOptions,
} from "./plan.ts";
import { type StackMode, naturalCompare } from "./naming.ts";
import { exposureFromExif, clamp, tick } from "./util.ts";
import { freeAll } from "./mem.ts";
import { say } from "./messages.ts";

/** One source frame, reduced to what the algorithms need — postMessage-safe. */
export interface StackInput {
  /** 16-bit PNG render of the source photo (from api.export.renderPhotos; an
   *  8-bit one where the device can't render 16 bits decodes the same way). */
  blob: Blob;
  /** Source filename — panorama capture order and output naming. */
  filename: string;
  /** Exposure time in seconds (api.library.shutterSeconds) — radiance HDR, exposure comp. */
  shutterSeconds?: number;
  /** EXIF aperture (f-number) — exposure compensation. */
  aperture?: number;
  /** EXIF ISO — exposure compensation. */
  iso?: number;
  /** EXIF 35mm-equivalent focal length — seeds the cylinder radius. */
  focal35?: number;
  /** Source pixel dimensions — drives the memory preflight (0 = unknown). */
  width: number;
  height: number;
}

export interface StackResult {
  blob: Blob;
  width: number;
  height: number;
  format: OutputFormat;
  thumbnail: Blob;
}

/** Cylindrical panoramas don't return a blob — their pixels leave through
 *  io.emitStrip as they blend, and the main thread assembles/encodes. */
export interface StripsResult {
  kind: "strips";
  width: number;
  height: number;
  /** The canvas was stitched sideways (a row tilted up or down) and must turn
   *  a quarter clockwise to stand upright. */
  quarterTurn: boolean;
}

export type ProgressCb = (frac: number, msg: string) => void;

/** Browser-side services the pipeline can't own: region decoding (renders
 *  decode and resample outside the wasm heap) and strip delivery. The worker
 *  provides the real ones; tests inject Mat-backed fakes. */
export interface PipelineIO {
  /** Decode source rows [syWork, syWork+shWork) of `input` at working scale
   *  workW×workH, as a 16UC3 Mat. */
  decodeRows(
    input: StackInput,
    syWork: number,
    shWork: number,
    workW: number,
    workH: number,
  ): Promise<Mat>;
  /** Decode a small full-frame preview (long edge ≈ `edge`) as an 8UC3 proxy
   *  for matching and the photometric and seam fits. */
  decodeSmall(input: StackInput, edge: number): Promise<Mat>;
  /** Deliver one blended canvas strip (16-bit RGB rows). */
  emitStrip(y: number, h: number, w: number, rgb16: Uint16Array): void;
}

/** Decode one input to a 16UC3 Mat, capped to the working resolution and (when
 *  `matchW/H` are set) resized to match the reference frame's dimensions. */
async function decodeOne(
  cv: CV,
  input: StackInput,
  cap: number,
  matchW = 0,
  matchH = 0,
): Promise<Mat> {
  const mat = await loadFrame16(cv, input.blob, cap);
  if (matchW > 0 && matchH > 0 && (mat.cols !== matchW || mat.rows !== matchH)) {
    const resized = new cv.Mat();
    cv.resize(mat, resized, new cv.Size(matchW, matchH), 0, 0, cv.INTER_AREA);
    mat.delete();
    return resized;
  }
  return mat;
}

/** Eager decode for the modes whose algorithms need every frame at once (HDR's
 *  merge classes, panorama's pairwise matching). Equal-size modes resize to the
 *  first frame. */
async function decodeFrames(
  cv: CV,
  inputs: StackInput[],
  mode: StackMode,
  cap: number,
  onProgress: ProgressCb,
): Promise<Mat[]> {
  const frames: Mat[] = [];
  for (let i = 0; i < inputs.length; i++) {
    const matchTo = mode !== "pano" && frames.length > 0 ? frames[0] : null;
    frames.push(
      await decodeOne(cv, inputs[i], cap, matchTo?.cols ?? 0, matchTo?.rows ?? 0),
    );
    onProgress(0.02 + 0.1 * ((i + 1) / inputs.length), say("Decoding {done}/{total}", { done: i + 1, total: inputs.length }));
    await tick();
  }
  return frames;
}

/** Run a full stack/merge. Focus/HDR/planar-pano resolve to an encoded blob +
 *  thumbnail; cylindrical panoramas stream strips through `io` and resolve to
 *  the canvas dimensions. Frees every Mat allocated. */
export async function runStack(
  cv: CV,
  inputs: StackInput[],
  opts: StackOptions,
  onProgress: ProgressCb,
  io?: PipelineIO,
): Promise<StackResult | StripsResult> {
  // Panoramas assume shooting order; sort by filename so selection order is moot.
  const ordered =
    opts.mode === "pano"
      ? [...inputs].sort((a, b) => naturalCompare(a.filename, b.filename))
      : inputs;

  // Reject runs that would exceed the wasm heap BEFORE decoding anything, with
  // an actionable message instead of a cryptic allocation failure minutes in.
  const pre = preflightMemory(
    opts.mode, ordered, opts.processingLongEdge, opts.panoBlend, opts.panoProjection,
  );
  if (!pre.ok) throw new Error(pre.reason);

  // Algorithms report progress in ~[0.15, 0.9]; forward it straight through.
  const stageProgress: ProgressCb = (frac, msg) => onProgress(Math.min(0.9, frac), msg);

  if (
    opts.mode === "pano" &&
    resolveProjection(opts.panoProjection, ordered.length) === "cylindrical"
  ) {
    if (!io) throw new Error("Cylindrical stitching requires the worker pipeline.");
    const sources: CylFrameSource[] = ordered.map((input) => {
      const long = Math.max(input.width, input.height);
      const s =
        opts.processingLongEdge && long > opts.processingLongEdge
          ? opts.processingLongEdge / long
          : 1;
      const workW = Math.max(1, Math.round(input.width * s));
      const workH = Math.max(1, Math.round(input.height * s));
      return {
        width: workW,
        height: workH,
        focal35: input.focal35,
        exposure: exposureFromExif(input.shutterSeconds, input.aperture, input.iso) ?? undefined,
        decodeRows: (sy, sh) => io.decodeRows(input, sy, sh, workW, workH),
        decodeSmall: (edge) => io.decodeSmall(input, edge),
      };
    });
    const { canvasW, canvasH, quarterTurn } = await stitchCylindrical(cv, sources, {
      nfeatures: FEATURE_COUNTS[opts.featureDensity],
      straighten: opts.panoStraighten,
      seams: opts.panoSeams,
      memoryBudget: WASM_BUDGET_BYTES,
      emitStrip: io.emitStrip,
      onProgress: stageProgress,
    });
    onProgress(1, say("Done"));
    return { kind: "strips", width: canvasW, height: canvasH, quarterTurn };
  }

  let hero: Mat;
  if (opts.mode === "focus") {
    // Lazy provider: each frame is decoded when the fusion asks for it and
    // consumed immediately — deep stacks never hold all sources at once. The
    // fusion calls the reference index first, which pins the matching size.
    let refW = 0;
    let refH = 0;
    const getFrame = async (i: number) => {
      const mat = await decodeOne(cv, ordered[i], opts.processingLongEdge, refW, refH);
      if (refW === 0) {
        refW = mat.cols;
        refH = mat.rows;
      }
      return mat;
    };
    hero = await focusStack(cv, getFrame, ordered.length, {
      align: opts.focusAlign,
      method: opts.focusMethod,
      contrastRadius: opts.focusContrastRadius,
      onProgress: stageProgress,
    });
  } else {
    onProgress(0.02, say("Decoding sources…"));
    const frames = await decodeFrames(cv, ordered, opts.mode, opts.processingLongEdge, onProgress);
    try {
      if (opts.mode === "hdr") {
        const exposureTimes = ordered.map((i) => i.shutterSeconds ?? null);
        hero = await hdrMerge(cv, frames, {
          align: opts.hdrAlign,
          method: opts.hdrMethod,
          tonemap: opts.hdrTonemap,
          deghost: opts.hdrDeghost,
          exposureTimes,
          release: true, // the frames are freed below too; freeAll skips them
          onProgress: stageProgress,
        });
      } else {
        // EXIF exposure ratios to the median frame — exact AE-sweep compensation
        // when every frame carries full exposure EXIF.
        const expos = ordered.map((i) => exposureFromExif(i.shutterSeconds, i.aperture, i.iso));
        let exposureGains: number[] | undefined;
        if (expos.every((e): e is number => e != null && e > 0)) {
          const sorted = [...expos].sort((a, b) => a - b);
          const ref = sorted[sorted.length >> 1];
          exposureGains = expos.map((e) => clamp(ref / e, 1 / 64, 64));
        }
        hero = await stitchPanorama(cv, frames, {
          blend: opts.panoBlend,
          seams: opts.panoSeams,
          exposureGains,
          nfeatures: FEATURE_COUNTS[opts.featureDensity],
          maxCanvasMP: opts.panoMaxCanvasMP,
          memoryBudget: WASM_BUDGET_BYTES,
          onProgress: stageProgress,
        });
      }
    } finally {
      freeAll(...frames);
    }
  }

  onProgress(0.92, say("Encoding output…"));
  await tick();
  const width = hero.cols;
  const height = hero.rows;
  const blob = await encodeOutput(cv, hero, opts.output, opts.jpegQuality);
  const thumbnail = await makeThumbnailBlob(cv, hero);
  hero.delete();

  onProgress(1, say("Done"));
  return { blob, width, height, format: opts.output, thumbnail };
}
