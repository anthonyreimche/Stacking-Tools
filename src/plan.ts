// Run options, defaults and validation. Pure (no DOM / no cv) so the option
// handling is unit-tested in Node.

import type { OutputFormat } from "./io.ts";
import type { CatalogPhoto, ExifData, ExportProgress, RenderedPhoto } from "./safelight.ts";
import type { StackInput } from "./pipeline.ts";
import type { StackMode } from "./naming.ts";
import { MODE_TEXT, say } from "./messages.ts";
import { isExposureBracket } from "./util.ts";
import type { FocusMethod } from "./focus.ts";
import type { DeghostLevel, HdrMethod, ToneMapper } from "./hdr.ts";
import type { PanoBlend } from "./pano.ts";

export type PanoProjection = "auto" | "cylindrical" | "planar";
export type FeatureDensity = "normal" | "high" | "veryhigh";

export const FEATURE_COUNTS: Record<FeatureDensity, number> = {
  normal: 4000,
  high: 8000,
  veryhigh: 16000,
};

export interface StackOptions {
  mode: StackMode;
  output: OutputFormat;
  /** Long-edge cap for the working resolution (0 = full resolution). */
  processingLongEdge: number;
  jpegQuality: number; // 0..1
  /** ORB feature pool for alignment/matching. More = better matches on
   *  low-texture scenes, slower. */
  featureDensity: FeatureDensity;

  // Focus stacking
  focusAlign: boolean;
  focusMethod: FocusMethod;
  focusContrastRadius: number;

  // HDR
  hdrAlign: boolean;
  hdrMethod: HdrMethod;
  hdrTonemap: ToneMapper;
  hdrDeghost: DeghostLevel;

  // Panorama
  panoProjection: PanoProjection;
  panoStraighten: boolean;
  /** Seam finding: route each pixel to exactly one frame along a least-difference
   *  path, so residual misalignment and subject motion don't ghost. */
  panoSeams: boolean;
  panoBlend: PanoBlend;
  panoMaxCanvasMP: number;
}

/** Auto projection: cylindrical for a row of 3+, planar for a 2-frame pair
 *  (architectural pairs keep straight lines straight on a plane). */
export function resolveProjection(p: PanoProjection, frameCount: number): "cylindrical" | "planar" {
  if (p === "auto") return frameCount >= 3 ? "cylindrical" : "planar";
  return p;
}

export const DEFAULT_OPTIONS: StackOptions = {
  mode: "focus",
  output: "tiff16",
  // 4000 px long edge by default: float pyramids at modern full sensor
  // resolution (30-60 MP) exceed the 1 GB wasm heap. "Full resolution" stays
  // selectable; the preflight check turns a doomed run into a clear message.
  processingLongEdge: 4000,
  jpegQuality: 0.92,
  featureDensity: "normal",

  focusAlign: true,
  focusMethod: "detail",
  focusContrastRadius: 15,

  hdrAlign: true,
  hdrMethod: "fusion",
  hdrTonemap: "reinhard",
  // Off matches Lightroom's default: replacement costs a little SNR in the
  // deghosted areas, so it's an explicit choice (one click in the preview).
  hdrDeghost: "off",

  panoProjection: "auto",
  panoStraighten: true,
  // The deghost blend is HYBRID (single-source detail + widened-ownership
  // tone), so it now both deghosts and blends smoothly — the best default.
  panoSeams: true,
  panoBlend: "multiband",
  panoMaxCanvasMP: 400,
};

/** Working-resolution presets offered in the UI (long edge, px; 0 = full). */
export const PROCESSING_PRESETS: { value: string; label: string; longEdge: number }[] = [
  { value: "full", label: "Full resolution", longEdge: 0 },
  { value: "6000", label: "6000 px", longEdge: 6000 },
  { value: "4000", label: "4000 px", longEdge: 4000 },
  { value: "3000", label: "3000 px", longEdge: 3000 },
  { value: "2000", label: "2000 px", longEdge: 2000 },
];

/** Fewest frames any merge mode can work with. */
export const MIN_FRAMES = 2;

/** Human-readable, per-mode reason the current selection can't run, or null. */
export function validateSelection(mode: StackMode, count: number): string | null {
  if (count < MIN_FRAMES) return say(MODE_TEXT[mode].tooFew, { count: MIN_FRAMES });
  return null;
}

const NAMED_SKIPS = 3;

function nameList(names: string[]): string {
  if (names.length <= NAMED_SKIPS) return names.join(", ");
  return say("{names} and {count} more", { names: names.slice(0, NAMED_SKIPS).join(", "), count: names.length - NAMED_SKIPS });
}

export interface RenderedSource {
  photo: { id: string };
  blob: Blob | null;
  /** Why there is no image, in Safelight's words. */
  failure?: string;
  /** What the image was made from, when that isn't the whole photo. */
  standIn?: string;
}

function standInNote(kind: string, names: string): string {
  switch (kind) {
    case "preview":
      return say("Used the camera's preview, as Safelight can't open the RAW yet: {names}.", { names });
    case "decoder":
      return say("Used a backup decoder, as the usual one failed, so colours and detail may differ: {names}.", { names });
    case "smaller":
      return say("Used a smaller version, as the whole photo is too large for this computer: {names}.", { names });
    case "incomplete":
      return say("Used what could be read, as the file is cut short on disk: {names}.", { names });
    default:
      return say("Not made from the whole photo: {names}.", { names });
  }
}

export interface RenderSummary<R extends RenderedSource> {
  /** The renders that produced an image. */
  usable: (R & { blob: Blob })[];
  /** Filenames of the selected photos that produced none, in selection order. */
  skipped: string[];
  /** Why the merge can't go ahead, when too few frames remain. */
  error: string | null;
  /** What the user should hear about a merge that goes ahead without some
   *  frames, or with some that weren't made from the whole photo. */
  note: string | null;
}

/** Sort the source renders of a merge into the frames it can use and the
 *  photos that fell out, so a frame lost to a failed render is reported rather
 *  than merged around. A photo the renderer never returned counts as skipped. */
export function summarizeRenders<R extends RenderedSource>(
  selected: { id: string; filename: string }[],
  rendered: R[],
): RenderSummary<R> {
  const usable = rendered.filter((r): r is R & { blob: Blob } => r.blob !== null);
  const have = new Set(usable.map((r) => r.photo.id));
  const skipped = selected.filter((p) => !have.has(p.id)).map((p) => p.filename);
  const reasons = [...new Set(rendered.flatMap((r) => (r.blob === null && r.failure ? [r.failure] : [])))];
  if (usable.length < MIN_FRAMES) {
    return {
      usable,
      skipped,
      error: [
        say(
          "Could not render enough of the selected photos to merge: {rendered} of {total} rendered, and a merge needs at least {min}. Skipped: {names}.",
          { rendered: usable.length, total: selected.length, min: MIN_FRAMES, names: nameList(skipped) },
        ),
        ...reasons,
      ].join(" "),
      note: null,
    };
  }
  const notes: string[] = [];
  if (skipped.length > 0) {
    const counts = { rendered: usable.length, total: selected.length, names: nameList(skipped) };
    notes.push(say("Using {rendered} of {total} photos; could not render {names}.", counts), ...reasons);
  }
  const madeFrom = new Map(usable.map((r) => [r.photo.id, r.standIn]));
  for (const kind of new Set(madeFrom.values())) {
    if (kind) notes.push(standInNote(kind, nameList(selected.filter((p) => madeFrom.get(p.id) === kind).map((p) => p.filename))));
  }
  return { usable, skipped, error: null, note: notes.length > 0 ? notes.join(" ") : null };
}

/** The worker's view of each usable render: only cloneable fields, the shutter
 *  in seconds as Safelight reads it, and the rendered size (the photo's when
 *  the renderer gave none) for the memory preflight. */
export function stackInputs(
  usable: (RenderedPhoto & { blob: Blob })[],
  shutterSeconds: (exif: Pick<ExifData, "shutterSpeed">) => number | null,
): StackInput[] {
  return usable.map((r) => ({
    blob: r.blob,
    filename: r.photo.filename,
    shutterSeconds: shutterSeconds(r.photo.exif) ?? undefined,
    aperture: r.photo.exif.aperture,
    iso: r.photo.exif.iso,
    focal35: r.photo.exif.focalLength35mm,
    width: r.width || r.photo.width || 0,
    height: r.height || r.photo.height || 0,
  }));
}

/** Render settings for a merge's sources: 16-bit PNG, so the merges see every
 *  bit the develop pipeline produces, at the long edge the merge works at
 *  (null = original size), since nothing past it is used. Everything the
 *  merges assume is pinned over the user's export defaults: sRGB (the merges'
 *  exposure maths reads sRGB-encoded values and the result is written
 *  untagged), no output sharpening (halos would be fused, stacked and
 *  aligned on), no metadata. A device that can't render 16 bits, or an app
 *  before 3.1.0, hands back an 8-bit PNG, which decodes the same way. */
export function sourceRenderSettings(longEdge: number): {
  format: "image/png";
  pngBitDepth: 16;
  longEdge: number | null;
  colorSpace: "srgb";
  sharpenAmount: 0;
  includeMetadata: false;
  includeLocation: false;
} {
  return {
    format: "image/png",
    pngBitDepth: 16,
    longEdge: longEdge > 0 ? longEdge : null,
    colorSpace: "srgb",
    sharpenAmount: 0,
    includeMetadata: false,
    includeLocation: false,
  };
}

/** Render a merge's source frames. The user's export processors (a watermark,
 *  a border) are left out: they would be fused into every frame of the result. */
export function renderSources(
  exportApi: {
    renderPhotos(
      photos: CatalogPhoto[],
      settings: ReturnType<typeof sourceRenderSettings>,
      onProgress: (p: ExportProgress) => void,
      options: { processors: false },
    ): Promise<RenderedPhoto[]>;
  },
  photos: CatalogPhoto[],
  longEdge: number,
  onProgress: (p: ExportProgress) => void,
): Promise<RenderedPhoto[]> {
  return exportApi.renderPhotos(photos, sourceRenderSettings(longEdge), onProgress, { processors: false });
}

// ── Merge preview ────────────────────────────────────────────────────────────
/** Long edge the preview's SOURCE renders use — enough for feature matching. */
export const PREVIEW_SOURCE_EDGE = 1600;
/** Working long edge preview merges run at — a few seconds, not minutes. */
export const PREVIEW_WORK_EDGE = 1100;

/** Suggest a merge mode from the frames' EXIF: a real spread of shutter speeds
 *  reads as an exposure bracket → HDR. Identical exposures can't distinguish a
 *  focus ramp from a panorama, so the caller keeps its current mode. */
export function suggestMode(shutterSeconds: (number | null)[]): StackMode | null {
  return isExposureBracket(shutterSeconds) ? "hdr" : null;
}

export function longEdgeForPreset(value: string): number {
  return PROCESSING_PRESETS.find((p) => p.value === value)?.longEdge ?? 0;
}

// ── Memory preflight ─────────────────────────────────────────────────────────
// OpenCV.js runs in a 1 GB wasm heap. The float pyramids the merges build are
// predictable multiples of the working pixel count, so a doomed run can be turned
// into an immediate, actionable error instead of a cryptic allocation failure
// minutes in. Estimates are deliberately conservative (rounded up).

/** Usable heap budget (bytes). The vendored OpenCV build's heap stops at
 *  1 GB (measured: 64 MB allocations fail past ~960 MB); 850 MB leaves
 *  headroom for fragmentation. */
export const WASM_BUDGET_BYTES = 850e6;

/** Peak working-memory multipliers (bytes per working pixel), calibrated on
 *  16-bit frames against the real wasm build: the largest size each merge
 *  completes at, so that the budget passes runs up to ~95% of it.
 *  focus — one frame's float pyramid in flight + the fused/best-energy
 *          accumulators; nothing is held per frame (the lazy provider), so
 *          depth doesn't matter. Completes up to ~11.7 MP at 4 or 16 frames;
 *  hdr   — every 16-bit frame (aligned copies replace the decoded ones) and
 *          the fusion's weight sum, result pyramid and one frame's float
 *          pyramid in flight. With alignment, a 3-frame bracket completes up
 *          to ~11.3 MP and a 5-frame one ~10.2 MP (radiance needs less);
 *  pano  — canvas-sized blend accumulators, seam weights and per-frame warps
 *          per canvas pixel, plus the 16-bit sources. A pair overlapping by
 *          ~90% completes up to a ~7.4 MP canvas multi-band, ~8.3 MP feather. */
const FOCUS_BYTES_PER_PX = 77;
const HDR_BYTES_PER_PX_PER_FRAME = 4.2;
const HDR_BYTES_PER_PX_TRANSIENT = 66.3;
const PANO_MULTIBAND_BYTES_PER_CANVAS_PX = 110;
const PANO_FEATHER_BYTES_PER_CANVAS_PX = 97;
const PANO_BYTES_PER_SRC_PX = 6;

/** Pixels of one frame after the working-resolution cap. Unknown source
 *  dimensions (width/height 0) fall back to a 24 MP guess — better a rough check
 *  than none. */
function effectivePixels(w: number, h: number, capLongEdge: number): number {
  const srcW = w > 0 ? w : 6000;
  const srcH = h > 0 ? h : 4000;
  const long = Math.max(srcW, srcH);
  if (!capLongEdge || long <= capLongEdge) return srcW * srcH;
  const s = capLongEdge / long;
  return Math.round(srcW * s) * Math.round(srcH * s);
}

export interface PreflightResult {
  ok: boolean;
  /** Estimated peak bytes (informational). */
  estimatedBytes: number;
  /** When !ok: a user-facing explanation with a suggested working resolution. */
  reason?: string;
}

/** Bytes per pixel of panorama canvas, by blend method. Exported for the
 *  stitcher's own re-check once the true (post-warp) canvas size is known. */
export function panoCanvasBytesPerPx(blend: PanoBlend): number {
  return blend === "feather"
    ? PANO_FEATHER_BYTES_PER_CANVAS_PX
    : PANO_MULTIBAND_BYTES_PER_CANVAS_PX;
}

/** Estimated peak bytes for a run at the given working-resolution cap. */
function estimateBytes(
  mode: StackMode,
  frames: { width: number; height: number }[],
  capLongEdge: number,
  panoBlend: PanoBlend,
): number {
  const px = frames.map((f) => effectivePixels(f.width, f.height, capLongEdge));
  const maxPx = Math.max(...px, 1);
  const sumPx = px.reduce((a, b) => a + b, 0);
  if (mode === "focus") return maxPx * FOCUS_BYTES_PER_PX;
  if (mode === "hdr")
    return sumPx * HDR_BYTES_PER_PX_PER_FRAME + maxPx * HDR_BYTES_PER_PX_TRANSIENT;
  // Canvas ≈ union of the warped frames; overlap makes it smaller than the
  // straight sum, so scale down a little. Warp expansion can exceed this — the
  // stitcher re-checks against the true canvas once alignment is known.
  return sumPx * 0.85 * panoCanvasBytesPerPx(panoBlend) + sumPx * PANO_BYTES_PER_SRC_PX;
}

/** Estimate peak wasm memory for a run and reject doomed ones with a suggestion.
 *  `frames` are the source dimensions (pre-cap). Cylindrical panoramas blend in
 *  memory-bounded strips, so they pass regardless of frame count — only an
 *  absurd canvas WIDTH (one strip row set no longer fits) is rejected. */
export function preflightMemory(
  mode: StackMode,
  frames: { width: number; height: number }[],
  capLongEdge: number,
  panoBlend: PanoBlend = "multiband",
  panoProjection: PanoProjection = "auto",
): PreflightResult {
  if (mode === "pano" && resolveProjection(panoProjection, frames.length) === "cylindrical") {
    const widths = frames.map((f) => {
      const srcW = f.width > 0 ? f.width : 6000;
      const long = Math.max(srcW, f.height > 0 ? f.height : 4000);
      const s = capLongEdge && long > capLongEdge ? capLongEdge / long : 1;
      return srcW * s * 0.95; // cylinder unwrap is slightly narrower
    });
    const canvasW = widths.reduce((a, b) => a + b, 0);
    // Mirrors planStrips' shallowest option: a 3-level blend needs 24 padded
    // rows at STRIP_BYTES_PER_PX; wider than that fits and the stitcher picks
    // the depth itself.
    const minStripBytes = canvasW * 24 * 128;
    if (minStripBytes <= WASM_BUDGET_BYTES * 0.6)
      return { ok: true, estimatedBytes: minStripBytes };
    return {
      ok: false,
      estimatedBytes: minStripBytes,
      reason: say("This panorama would be ~{width} px wide — too wide to blend even in strips. Lower the Working resolution or split the row.", {
        width: Math.round(canvasW),
      }),
    };
  }

  const estimatedBytes = estimateBytes(mode, frames, capLongEdge, panoBlend);
  if (estimatedBytes <= WASM_BUDGET_BYTES) return { ok: true, estimatedBytes };

  // Suggest the largest preset that would fit.
  const suggestion = PROCESSING_PRESETS.filter((p) => p.longEdge > 0)
    .sort((a, b) => b.longEdge - a.longEdge)
    .find((p) => estimateBytes(mode, frames, p.longEdge, panoBlend) <= WASM_BUDGET_BYTES);

  const need = Math.round(estimatedBytes / 1e6);
  return {
    ok: false,
    estimatedBytes,
    reason: suggestion
      ? say(MODE_TEXT[mode].tooBig, { size: need, preset: suggestion.label })
      : say(MODE_TEXT[mode].tooBigAtAny, { size: need }),
  };
}
