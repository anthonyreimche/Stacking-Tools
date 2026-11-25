// Stacking Tools — entry, Library panel and run orchestration.
//
// Bundled with esbuild (`npm run build`): JSX compiles to h(...) calls and React
// comes from api.react at activate() time — never bundle your own copy. The heavy
// lifting (OpenCV load, decode, align/fuse/stitch, encode, catalogue write) lives in
// the sibling modules; this file is the registration glue and the panel UI.

import type { SafelightAPI, CatalogPhoto, NoticeHandle } from "./safelight.ts";
import type { StackInput, StackResult } from "./pipeline.ts";
import type { RunMessage } from "./worker.ts";
import { addStackedPhoto } from "./catalog-out.ts";
import {
  DEFAULT_OPTIONS,
  PROCESSING_PRESETS,
  longEdgeForPreset,
  summarizeRenders,
  renderSources,
  validateSelection,
  type StackOptions,
} from "./plan.ts";
import { type StackMode, MODE_LABEL } from "./naming.ts";
import { OUTPUT_MIME, type OutputFormat } from "./io.ts";
import { encodeTiffBlob } from "./tiff.ts";
import { createMergeDialog, type MergeDialogHandle } from "./merge-dialog.tsx";

const ID = "com.safelight.stacking-tools";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let api: SafelightAPI = null as any;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let React: any = null;

/** esbuild JSX factory (jsxFactory "h"). */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function h(type: any, props?: any, ...children: any[]): any {
  return React.createElement(type, props, ...children);
}

const cat = () => api.stores.useCatalogStore;
type CSS = { [k: string]: string | number };

// ── Run state store (busy / progress / status) ───────────────────────────────
interface RunState {
  busy: boolean;
  progress: { frac: number; msg: string } | null;
  status: string;
  statusKind: "idle" | "ok" | "error";
  setBusy: (b: boolean) => void;
  setProgress: (p: { frac: number; msg: string } | null) => void;
  setStatus: (s: string, kind: "idle" | "ok" | "error") => void;
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let store: any = null;
let mergeDialog: MergeDialogHandle | null = null;

// ── Worker client ────────────────────────────────────────────────────────────
// OpenCV runs in a dedicated worker: Embind needs new Function(), which the
// renderer CSP forbids; the worker's own context has no CSP. See worker.ts.
let worker: Worker | null = null;

function getWorker(): Worker {
  if (!worker) worker = new Worker(api.assetUrl("dist/worker.js"));
  return worker;
}

/** Drop the worker so the next run starts a fresh one. Called after any failed
 *  run: an aborted/OOM'd wasm heap can be wedged, and a clean engine reload
 *  (~2 s) beats corrupt results. */
function recycleWorker(): void {
  worker?.terminate();
  worker = null;
}

interface StripMsg {
  type: "strip";
  y: number;
  h: number;
  w: number;
  data: Uint16Array;
}

/** Post a run to the worker and resolve on done / reject on error. Cylindrical
 *  panoramas stream 16-bit strips which are assembled and encoded here on the
 *  main thread (the renderer heap is far larger than the worker's wasm heap).
 *  The caller's busy guard serializes runs, so one listener pair is safe. */
function runInWorker(
  inputs: StackInput[],
  opts: ReturnType<typeof readOptions>,
  onProgress: (frac: number, msg: string) => void,
): Promise<StackResult> {
  return new Promise<StackResult>((resolve, reject) => {
    const w = getWorker();
    const strips: StripMsg[] = [];
    const onMessage = (e: MessageEvent) => {
      const m = e.data as
        | { type: "progress"; frac: number; msg: string }
        | StripMsg
        | ({ type: "done" } & StackResult)
        | { type: "done-strips"; width: number; height: number }
        | { type: "error"; message: string };
      if (m.type === "progress") {
        onProgress(m.frac, m.msg);
        return;
      }
      if (m.type === "strip") {
        strips.push(m);
        return;
      }
      cleanup();
      if (m.type === "done") resolve(m);
      else if (m.type === "done-strips") {
        onProgress(0.97, "Encoding output…");
        assembleStrips(strips, m.width, m.height, opts).then(resolve, reject);
      } else reject(new Error(m.message));
    };
    const onError = (e: ErrorEvent) => {
      cleanup();
      reject(new Error(e.message || "The processing worker failed to start."));
      recycleWorker();
    };
    const cleanup = () => {
      w.removeEventListener("message", onMessage);
      w.removeEventListener("error", onError);
    };
    w.addEventListener("message", onMessage);
    w.addEventListener("error", onError);
    const msg: RunMessage = {
      type: "run",
      vendorUrl: api.assetUrl("dist/vendor/opencv.js"),
      inputs,
      opts,
    };
    w.postMessage(msg);
  });
}

// One merge at a time crosses the worker: full runs and dialogue previews share
// this tail so a preview requested mid-merge waits instead of corrupting state.
let workerTail: Promise<unknown> = Promise.resolve();

function enqueueMerge<T>(job: () => Promise<T>): Promise<T> {
  const next = workerTail.then(job, job);
  workerTail = next.catch(() => undefined);
  return next;
}

/** Canvas-format encodes need an RGBA buffer of the whole image; past this many
 *  pixels we fall back to the size-unlimited TIFF writer. */
const CANVAS_ENCODE_MAX_PX = 60e6;

async function assembleStrips(
  strips: StripMsg[],
  width: number,
  height: number,
  opts: ReturnType<typeof readOptions>,
): Promise<StackResult> {
  const full = new Uint16Array(width * height * 3);
  for (const s of strips) full.set(s.data, s.y * width * 3);

  const thumbnail = thumbnailFromRGB16(full, width, height);

  let format = opts.output;
  if (format !== "tiff16" && width * height > CANVAS_ENCODE_MAX_PX) format = "tiff16";

  let blob: Blob;
  if (format === "tiff16") {
    blob = encodeTiffBlob({ data: full, width, height, bitsPerSample: 16 });
  } else {
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0, j = 0; i < full.length; i += 3, j += 4) {
      rgba[j] = full[i] >> 8;
      rgba[j + 1] = full[i + 1] >> 8;
      rgba[j + 2] = full[i + 2] >> 8;
      rgba[j + 3] = 255;
    }
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable for encode");
    ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
    blob = await canvas.convertToBlob({
      type: OUTPUT_MIME[format],
      quality: opts.jpegQuality,
    });
  }
  return { blob, width, height, format, thumbnail: await thumbnail };
}

/** Grid thumbnail by direct box sampling — no canvas size limits involved. */
async function thumbnailFromRGB16(
  rgb16: Uint16Array,
  width: number,
  height: number,
  maxSize = 768,
): Promise<Blob> {
  const scale = Math.min(1, maxSize / Math.max(width, height));
  const tw = Math.max(1, Math.round(width * scale));
  const th = Math.max(1, Math.round(height * scale));
  const rgba = new Uint8ClampedArray(tw * th * 4);
  for (let y = 0; y < th; y++) {
    const sy = Math.min(height - 1, Math.round(y / scale));
    for (let x = 0; x < tw; x++) {
      const sx = Math.min(width - 1, Math.round(x / scale));
      const si = (sy * width + sx) * 3;
      const di = (y * tw + x) * 4;
      rgba[di] = rgb16[si] >> 8;
      rgba[di + 1] = rgb16[si + 1] >> 8;
      rgba[di + 2] = rgb16[si + 2] >> 8;
      rgba[di + 3] = 255;
    }
  }
  const canvas = new OffscreenCanvas(tw, th);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas unavailable for thumbnail");
  ctx.putImageData(new ImageData(rgba, tw, th), 0, 0);
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.82 });
}

// ── Options (persisted in api.settings) ──────────────────────────────────────
function readOptions(): StackOptions {
  const g = <T,>(k: string, d: T): T => api.settings.get(k, d);
  return {
    mode: g("mode", DEFAULT_OPTIONS.mode) as StackMode,
    output: g("output", DEFAULT_OPTIONS.output) as OutputFormat,
    processingLongEdge: longEdgeForPreset(g("processing", "4000")),
    jpegQuality: DEFAULT_OPTIONS.jpegQuality,
    featureDensity: g("featureDensity", DEFAULT_OPTIONS.featureDensity),
    focusAlign: g("focusAlign", DEFAULT_OPTIONS.focusAlign),
    focusMethod: g("focusMethod", DEFAULT_OPTIONS.focusMethod),
    focusContrastRadius: DEFAULT_OPTIONS.focusContrastRadius,
    hdrAlign: g("hdrAlign", DEFAULT_OPTIONS.hdrAlign),
    hdrMethod: g("hdrMethod", DEFAULT_OPTIONS.hdrMethod),
    hdrTonemap: g("hdrTonemap", DEFAULT_OPTIONS.hdrTonemap),
    hdrDeghost: g("hdrDeghost", DEFAULT_OPTIONS.hdrDeghost),
    panoProjection: g("panoProjection", DEFAULT_OPTIONS.panoProjection),
    panoStraighten: g("panoStraighten", DEFAULT_OPTIONS.panoStraighten),
    panoSeams: g("panoSeams", DEFAULT_OPTIONS.panoSeams),
    panoBlend: g("panoBlend", DEFAULT_OPTIONS.panoBlend),
    panoMaxCanvasMP: DEFAULT_OPTIONS.panoMaxCanvasMP,
  };
}

// ── The run flow ─────────────────────────────────────────────────────────────
// Feedback goes through the run store and a notice (api.ui.notify): one notice
// carries the run's progress, and the result replaces it, so a notice the user
// dismissed mid-run doesn't hide the result.
//
// `photos` is the set locked in by the merge dialogue; without it the current
// Library selection is used.
let runNotice: NoticeHandle | null = null;

function noteProgress(message: string, progress: number): void {
  if (runNotice) runNotice.update({ message, progress });
  else runNotice = api.ui.notify({ message, progress });
}

function noteResult(message: string, tone: "success" | "warning" | "error"): void {
  runNotice?.close();
  runNotice = null;
  api.ui.notify({ message, tone });
}

async function run(mode: StackMode, photos?: CatalogPhoto[]): Promise<void> {
  const rs = store.getState() as RunState;
  if (rs.busy) {
    api.ui.notify({ message: "Stacking Tools is already working on a merge.", tone: "error" });
    return;
  }

  api.settings.set("mode", mode); // reflect the chosen mode in the panel
  const c = cat().getState();
  const selected = photos ?? selectionPhotos(c.photos, c.selectedIds);

  const err = validateSelection(mode, selected.length);
  if (err) {
    rs.setStatus(err, "error");
    api.ui.notify({ message: err, tone: "error" });
    return;
  }

  const opts = { ...readOptions(), mode };
  const progress = (frac: number, msg: string) => {
    (store.getState() as RunState).setProgress({ frac, msg });
    noteProgress(`${MODE_LABEL[mode]} — ${msg}`, frac);
  };

  rs.setBusy(true);
  rs.setStatus("", "idle");
  progress(0, "Preparing…");
  try {
    progress(0.005, "Rendering source photos…");
    const rendered = await renderSources(
      api.export,
      selected,
      opts.processingLongEdge,
      (p) => progress(0.005 + 0.015 * (p.total ? p.done / p.total : 0), `Rendering ${p.done}/${p.total}`),
    );
    const { usable, error, note } = summarizeRenders(selected, rendered);
    if (error) throw new Error(error);

    // Only cloneable fields cross the worker boundary; the full CatalogPhoto
    // records stay here for the catalogue write. Rendered dimensions feed the
    // memory preflight.
    const sourcePhotos = usable.map((r) => r.photo);
    const inputs: StackInput[] = usable.map((r) => ({
      blob: r.blob,
      filename: r.photo.filename,
      shutterSpeed: r.photo.exif?.shutterSpeed as string | undefined,
      aperture: r.photo.exif?.aperture as number | undefined,
      iso: r.photo.exif?.iso as number | undefined,
      focal35: r.photo.exif?.focalLength35mm as number | undefined,
      width: r.width || r.photo.width || 0,
      height: r.height || r.photo.height || 0,
    }));

    const result = await enqueueMerge(() => runInWorker(inputs, opts, progress));
    const added = await addStackedPhoto(api, sourcePhotos, result, mode);
    if (!added.ok) throw new Error(added.reason ?? "Failed to save the result.");

    // Select the new photo so it's easy to find.
    if (added.id) {
      cat().getState().select(added.id);
      cat().getState().setActivePhoto(added.id);
    }
    const saved = `${MODE_LABEL[mode]} saved as ${added.filename}.`;
    (store.getState() as RunState).setStatus(note ? `${saved} ${note}` : saved, "ok");
    if (note) noteResult(`${saved} ${note}`, "warning");
    else noteResult(saved, "success");
  } catch (e) {
    const msg = (e as Error)?.message ?? String(e);
    (store.getState() as RunState).setStatus(msg, "error");
    noteResult(`${MODE_LABEL[mode]} failed: ${msg}`, "error");
    recycleWorker(); // a failed run may leave the wasm heap wedged
  } finally {
    const s = store.getState() as RunState;
    s.setBusy(false);
    s.setProgress(null);
  }
}

// ── Styles (selection strip, rendered inside the merge dialogue) ───────────────
const S: Record<string, CSS> = {
  strip: { display: "flex", gap: "4px", flexWrap: "wrap" },
  thumb: { width: "44px", height: "44px", borderRadius: "3px", overflow: "hidden", background: "var(--color-surface-3)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 },
  thumbImg: { width: "100%", height: "100%", objectFit: "cover", display: "block" },
  thumbMore: { width: "44px", height: "44px", borderRadius: "3px", background: "var(--color-surface-2)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "10px", color: "var(--color-text-secondary)", flexShrink: 0 },
};

/** How many selection thumbnails the strip shows before collapsing to "+N". */
const STRIP_MAX = 12;

/** The current Library selection, in merge order (natural filename order — the
 *  order panoramas stitch in and outputs are named from). */
function selectionPhotos(photos: CatalogPhoto[], selectedIds: Set<string>): CatalogPhoto[] {
  return photos
    .filter((p) => selectedIds.has(p.id))
    .sort((a, b) => a.filename.localeCompare(b.filename, undefined, { numeric: true, sensitivity: "base" }));
}

function SelectionStrip({ photos }: { photos: CatalogPhoto[] }) {
  const shown = photos.slice(0, STRIP_MAX);
  const extra = photos.length - shown.length;
  return h(
    "div",
    { style: S.strip },
    ...shown.map((p) =>
      h(
        "div",
        { key: p.id, style: S.thumb, title: p.filename },
        p.thumbnailUrl
          ? h("img", { src: p.thumbnailUrl, style: S.thumbImg, draggable: false, alt: p.filename })
          : h("span", { style: { fontSize: "14px", color: "var(--color-text-muted)" } }, "▢"),
      ),
    ),
    extra > 0 ? h("div", { style: S.thumbMore, title: `${extra} more` }, `+${extra}`) : null,
  );
}

/** Per-mode option fields, rendered inside the merge dialogue. `set` persists
 *  the option and re-previews. Explanations ride as hover tooltips — visible
 *  hint text made the dialogue a wall of words. */
function modeOptionFields(set: (k: string, v: unknown) => void, selCount: number): unknown[] {
  const { SegmentedControl, Select, Toggle, Field } = api.ui;
  const field = (key: string, label: string, tip: string | null, control: unknown): unknown =>
    h("div", { key, title: tip ?? undefined }, h(Field, { label }, control));
  const opts = readOptions();
  const mode = opts.mode;
  if (mode === "focus")
    return [
      field("fa", "Auto-align frames", "Register each slice to its neighbour (shift, rotation, focus-breathing scale) and match its brightness to the reference frame.",
        h(Toggle, { checked: opts.focusAlign, onChange: (v: boolean) => set("focusAlign", v) })),
      field("fm", "Method", null,
        h(SegmentedControl, {
          value: opts.focusMethod, size: "sm",
          onChange: (v: string) => set("focusMethod", v),
          options: [
            { value: "detail", label: "Detail", title: "Max-contrast pyramid fusion — sharpest, most detail" },
            { value: "smooth", label: "Smooth", title: "Contrast-weighted average — calmer on noise" },
          ],
        })),
    ];
  if (mode === "hdr")
    return [
      field("ha", "Auto-align frames", "Align handheld brackets across exposures.",
        h(Toggle, { checked: opts.hdrAlign, onChange: (v: boolean) => set("hdrAlign", v) })),
      field("hd", "Deghost", "Where subjects moved between frames, use the reference exposure instead — stops ghosting in handheld brackets.",
        h(SegmentedControl, {
          value: opts.hdrDeghost, size: "sm",
          onChange: (v: string) => set("hdrDeghost", v),
          options: [
            { value: "off", label: "Off" },
            { value: "low", label: "Low" },
            { value: "medium", label: "Med" },
            { value: "high", label: "High" },
          ],
        })),
      field("hm", "Method", null,
        h(SegmentedControl, {
          value: opts.hdrMethod, size: "sm",
          onChange: (v: string) => set("hdrMethod", v),
          options: [
            { value: "fusion", label: "Exposure fusion", title: "Mertens fusion — ready to use, no tone mapping (recommended)" },
            { value: "radiance", label: "Radiance", title: "Debevec radiance map + tone mapping — needs EXIF shutter speeds" },
          ],
        })),
      opts.hdrMethod === "radiance"
        ? field("ht", "Tone mapping", null,
            h(Select, {
              value: opts.hdrTonemap,
              onChange: (v: string) => set("hdrTonemap", v),
              options: [
                { value: "reinhard", label: "Photographic (natural)" },
                { value: "drago", label: "Drago (logarithmic)" },
                { value: "mantiuk", label: "Mantiuk (contrast)" },
              ],
            }))
        : null,
    ];
  const planarActive =
    opts.panoProjection === "planar" ||
    (opts.panoProjection === "auto" && selCount > 0 && selCount < 3);
  return [
    field("pp", "Projection", "Cylindrical for a swept row of shots; planar keeps straight lines straight for 2-frame architectural pairs.",
      h(Select, {
        value: opts.panoProjection,
        onChange: (v: string) => set("panoProjection", v),
        options: [
          { value: "auto", label: "Auto (cylindrical for 3+ frames)" },
          { value: "cylindrical", label: "Cylindrical" },
          { value: "planar", label: "Planar" },
        ],
      })),
    field("ps", "Straighten horizon", "Level the camera track (wave correction).",
      h(Toggle, { checked: opts.panoStraighten, onChange: (v: boolean) => set("panoStraighten", v) })),
    field("psm", "Deghost", "Give every pixel to a single frame, cut where neighbours agree best — removes the ghosting a cross-fade leaves in overlaps (parallax, moving subjects), but can reveal small brightness differences along the cuts.",
      h(Toggle, { checked: opts.panoSeams, onChange: (v: boolean) => set("panoSeams", v) })),
    planarActive
      ? field("pb", "Blend", null,
          h(SegmentedControl, {
            value: opts.panoBlend, size: "sm",
            onChange: (v: string) => set("panoBlend", v),
            options: [
              { value: "multiband", label: "Multi-band", title: "Seamless multi-resolution blend (recommended)" },
              { value: "feather", label: "Feather", title: "Faster distance-weighted blend" },
            ],
          }))
      : null,
    field("pf", "Feature matching", "How many alignment features to detect. Raise it for low-texture scenes that fail to match.",
      h(Select, {
        value: opts.featureDensity,
        onChange: (v: string) => set("featureDensity", v),
        options: [
          { value: "normal", label: "Normal (fast)" },
          { value: "high", label: "High — low-texture scenes" },
          { value: "veryhigh", label: "Very high — difficult scenes, slow" },
        ],
      })),
  ];
}

// ── Activation ───────────────────────────────────────────────────────────────
export function activate(_api: SafelightAPI): void {
  api = _api;
  React = api.react;

  store = api.stores.create((set: (p: Partial<RunState>) => void) => ({
    busy: false,
    progress: null,
    status: "",
    statusKind: "idle" as const,
    setBusy: (busy: boolean) => set({ busy }),
    setProgress: (progress: RunState["progress"]) => set({ progress }),
    setStatus: (status: string, statusKind: RunState["statusKind"]) => set({ status, statusKind }),
  }));

  // The whole UI is the Lightroom-style preview dialogue: hosted in the Library
  // chrome, entered from the grid context menu or the keybinding. Progress and
  // results surface in a notice, so no dock panel is needed.
  mergeDialog = createMergeDialog({
    api,
    react: React,
    readOptions,
    setOption: (k, v) => api.settings.set(k, v),
    resolvePhotos: (ids) => {
      const c = cat().getState();
      if (ids && ids.length >= 2) {
        const wanted = new Set(ids);
        return selectionPhotos(c.photos, wanted);
      }
      return selectionPhotos(c.photos, c.selectedIds);
    },
    runMerge: (inputs, opts, onProgress) =>
      enqueueMerge(() => runInWorker(inputs, opts, onProgress)),
    commitMerge: (mode, photos) => void run(mode, photos),
    isRunBusy: () => (store.getState() as RunState).busy,
    SelectionStrip,
    renderModeOptions: modeOptionFields,
  });
  api.registerSlot({
    id: `${ID}.merge-dialog`,
    slot: "library-toolbar",
    component: mergeDialog.MergeDialogHost,
    order: 200,
  });
  api.registerGridMenuItem({
    id: `${ID}.merge`,
    label: (ids) => `Merge ${ids.length} photos…`,
    enabled: (ids) => ids.length >= 2,
    onClick: (ids) => mergeDialog?.openMergeDialog(ids),
  });

  api.registerKeybinding({
    id: `${ID}.run`,
    label: "Merge selected photos (preview)",
    category: "Library",
    defaultCombo: "Ctrl+Shift+K",
    handler: () => mergeDialog?.openMergeDialog(),
  });

  api.registerSettings({
    title: "Stacking Tools",
    keywords: ["focus stack", "hdr", "exposure fusion", "panorama", "stitch", "merge", "bracket"],
    fields: [
      {
        key: "output",
        label: "Default output format",
        type: "select",
        default: DEFAULT_OPTIONS.output,
        hint: "How merged results are written to disk. 16-bit TIFF keeps the precision of the 16-bit source renders and of the blend.",
        options: [
          { value: "tiff16", label: "16-bit TIFF (best quality)" },
          { value: "png", label: "PNG (8-bit lossless)" },
          { value: "jpeg", label: "JPEG (smallest)" },
        ],
      },
      {
        key: "processing",
        label: "Working resolution",
        type: "select",
        default: "4000",
        hint: "The size merges run at. Full resolution needs the most memory; doomed runs are refused with a suggestion.",
        options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: p.label })),
      },
      {
        key: "focusAlign",
        label: "Focus: auto-align frames",
        type: "boolean",
        default: DEFAULT_OPTIONS.focusAlign,
        hint: "Correct the slight scale/shift (focus breathing) between focus-bracketed frames.",
      },
      {
        key: "hdrAlign",
        label: "HDR: auto-align frames",
        type: "boolean",
        default: DEFAULT_OPTIONS.hdrAlign,
        hint: "Align handheld exposure brackets before merging.",
      },
      {
        key: "hdrDeghost",
        label: "HDR: deghost",
        type: "select",
        default: DEFAULT_OPTIONS.hdrDeghost,
        hint: "Replace subject motion between frames with the reference exposure's content. Higher catches subtler motion but trades a little noise in the replaced areas.",
        options: [
          { value: "off", label: "Off" },
          { value: "low", label: "Low" },
          { value: "medium", label: "Medium" },
          { value: "high", label: "High" },
        ],
      },
      {
        key: "panoProjection",
        label: "Panorama: projection",
        type: "select",
        default: DEFAULT_OPTIONS.panoProjection,
        hint: "Cylindrical suits swept rows (3+ frames) and keeps wide panoramas undistorted; planar suits 2-frame architectural pairs.",
        options: [
          { value: "auto", label: "Auto (cylindrical for 3+ frames)" },
          { value: "cylindrical", label: "Cylindrical" },
          { value: "planar", label: "Planar" },
        ],
      },
      {
        key: "panoStraighten",
        label: "Panorama: straighten horizon",
        type: "boolean",
        default: DEFAULT_OPTIONS.panoStraighten,
        hint: "Removes the vertical drift a handheld sweep accumulates.",
      },
      {
        key: "panoSeams",
        label: "Panorama: deghost",
        type: "boolean",
        default: DEFAULT_OPTIONS.panoSeams,
        hint: "Each pixel comes from exactly one frame, cut along the best-matching path — removes parallax and motion ghosts, but can reveal small brightness differences along the cuts.",
      },
      {
        key: "panoBlend",
        label: "Panorama: blend (planar projection)",
        type: "select",
        default: DEFAULT_OPTIONS.panoBlend,
        hint: "Multi-band gives seamless results; feather is faster.",
        options: [
          { value: "multiband", label: "Multi-band (seamless)" },
          { value: "feather", label: "Feather (fast)" },
        ],
      },
      {
        key: "featureDensity",
        label: "Feature matching",
        type: "select",
        default: DEFAULT_OPTIONS.featureDensity,
        hint: "How many alignment features to detect. Raise it for low-texture scenes that fail to match.",
        options: [
          { value: "normal", label: "Normal (fast)" },
          { value: "high", label: "High" },
          { value: "veryhigh", label: "Very high (slow)" },
        ],
      },
    ],
  });
}

export function deactivate(): void {
  runNotice = null;
  mergeDialog?.disposeMergeDialog();
  mergeDialog = null;
  worker?.terminate();
  worker = null;
  // The host sweeps the panel, grid menu items, keybinding, settings and notices
  // this extension registered when it is disabled or uninstalled.
}
