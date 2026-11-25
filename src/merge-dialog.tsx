// Merge preview dialogue — the Lightroom-style workflow: pick frames, see a fast
// low-resolution merge of them immediately, tune the options against that live
// preview, then commit the full-resolution merge as a background run.
//
// The dialogue is hosted by a "library-toolbar" slot component (always mounted
// while the Library is on screen) rendering a fixed-inset overlay, the same shape
// core dialogues use. Styled with inline styles + theme CSS vars — runtime-loaded
// bundles aren't Tailwind-scanned. The photo set is LOCKED when the dialogue opens;
// changing the grid selection mid-preview doesn't change what merges.
//
// Preview pipeline: sources render once per open at PREVIEW_SOURCE_EDGE through
// the normal develop pipeline, then every option change re-runs the merge in the
// shared worker at PREVIEW_WORK_EDGE (seconds, not minutes). A sequence ticket
// drops stale results; option changes while a preview is computing re-queue.

import type { SafelightAPI, CatalogPhoto } from "./safelight.ts";
import type { StackInput, StackResult } from "./pipeline.ts";
import {
  PREVIEW_SOURCE_EDGE,
  PREVIEW_WORK_EDGE,
  suggestMode,
  validateSelection,
  summarizeRenders,
  renderSources,
  PROCESSING_PRESETS,
  longEdgeForPreset,
  type StackOptions,
} from "./plan.ts";
import { MODE_LABEL, type StackMode } from "./naming.ts";

type CSS = { [k: string]: string | number };

export interface MergeDialogContext {
  api: SafelightAPI;
  /** The app's React instance (api.react). */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  react: any;
  readOptions(): StackOptions;
  setOption(key: string, value: unknown): void;
  /** Photos for the given ids (or the current selection), in merge order. */
  resolvePhotos(ids?: string[]): CatalogPhoto[];
  /** Merge `inputs` in the shared worker (queued behind any running merge). */
  runMerge(
    inputs: StackInput[],
    opts: StackOptions,
    onProgress: (frac: number, msg: string) => void,
  ): Promise<StackResult>;
  /** Kick the full-resolution background merge for the locked photo set. */
  commitMerge(mode: StackMode, photos: CatalogPhoto[]): void;
  /** True while a full merge run is underway (Merge button disables). */
  isRunBusy(): boolean;
  /** Selection thumbnail strip, shared with the panel. */
  SelectionStrip: (props: { photos: CatalogPhoto[] }) => unknown;
  /** Per-mode option fields, shared with the panel. */
  renderModeOptions(set: (k: string, v: unknown) => void, selCount: number): unknown[];
}

interface DialogState {
  open: boolean;
  photos: CatalogPhoto[];
  previewUrl: string | null;
  previewW: number;
  previewH: number;
  previewBusy: boolean;
  previewMsg: string;
  previewFrac: number;
  previewError: string | null;
  /** Frames left out of the preview because their render failed. */
  sourceNote: string | null;
  patch: (p: Partial<DialogState>) => void;
}

const S: Record<string, CSS> = {
  backdrop: { position: "fixed", inset: 0, zIndex: 900, display: "flex", alignItems: "center", justifyContent: "center", background: "rgba(0,0,0,0.5)" },
  card: { display: "flex", width: "min(94vw, 1040px)", height: "min(90vh, 720px)", borderRadius: "8px", border: "1px solid var(--color-border)", background: "var(--color-surface-1)", boxShadow: "0 12px 48px rgba(0,0,0,0.5)", overflow: "hidden" },
  previewPane: { flex: 1, minWidth: 0, display: "flex", alignItems: "center", justifyContent: "center", position: "relative", background: "var(--color-surface-0, #161616)" },
  previewImg: { maxWidth: "100%", maxHeight: "100%", objectFit: "contain", display: "block" },
  previewOverlay: { position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "10px", background: "rgba(0,0,0,0.45)", padding: "24px", textAlign: "center" },
  overlayMsg: { fontSize: "11px", color: "#eee", maxWidth: "360px", lineHeight: 1.5 },
  overlayBar: { width: "240px" },
  sidebar: { width: "280px", flexShrink: 0, display: "flex", flexDirection: "column", borderLeft: "1px solid var(--color-border)", fontSize: "11px", color: "var(--color-text-primary)" },
  sideScroll: { flex: 1, minHeight: 0, overflowY: "auto", padding: "12px", display: "flex", flexDirection: "column", gap: "10px" },
  sideTitle: { fontSize: "13px", fontWeight: 600 },
  sideCount: { fontSize: "10px", color: "var(--color-text-secondary)" },
  footer: { display: "flex", gap: "8px", padding: "12px", borderTop: "1px solid var(--color-border)" },
  error: { fontSize: "10px", lineHeight: 1.45, color: "var(--color-flag-reject, #e06666)" },
};

export interface MergeDialogHandle {
  /** The slot component hosting the dialogue overlay. */
  MergeDialogHost: () => unknown;
  /** Open for the given photo ids (or the current selection). */
  openMergeDialog(ids?: string[]): void;
  /** Drop any object URL and pending preview (extension deactivate). */
  disposeMergeDialog(): void;
}

export function createMergeDialog(ctx: MergeDialogContext): MergeDialogHandle {
  const { api, react: React } = ctx;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const h = (type: any, props?: any, ...children: any[]): any =>
    React.createElement(type, props, ...children);

  const store = api.stores.create<DialogState>((set: (p: Partial<DialogState>) => void) => ({
    open: false,
    photos: [],
    previewUrl: null,
    previewW: 0,
    previewH: 0,
    previewBusy: false,
    previewMsg: "",
    previewFrac: 0,
    previewError: null,
    sourceNote: null,
    patch: (p: Partial<DialogState>) => set(p),
  }));

  // ── Preview orchestration ──────────────────────────────────────────────────
  let seq = 0; // stale-result ticket
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;
  let sources: { key: string; inputs: StackInput[]; note: string | null } | null = null;

  const setUrl = (url: string | null, w = 0, h = 0) => {
    const prev = store.getState().previewUrl;
    if (prev) URL.revokeObjectURL(prev);
    store.getState().patch({ previewUrl: url, previewW: w, previewH: h });
  };

  async function ensureSources(photos: CatalogPhoto[], ticket: number): Promise<StackInput[]> {
    const key = photos.map((p) => p.id).join("|");
    if (sources?.key === key) {
      store.getState().patch({ sourceNote: sources.note });
      return sources.inputs;
    }
    const rendered = await renderSources(
      api.export,
      photos,
      PREVIEW_SOURCE_EDGE,
      (p) => {
        if (ticket === seq)
          store.getState().patch({ previewMsg: `Rendering sources ${p.done}/${p.total}…` });
      },
    );
    const { usable, error, note } = summarizeRenders(photos, rendered);
    if (error) throw new Error(error);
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
    sources = { key, inputs, note };
    store.getState().patch({ sourceNote: note });
    return inputs;
  }

  async function computePreview(): Promise<void> {
    const ticket = ++seq;
    const { photos, patch } = store.getState();
    patch({ previewBusy: true, previewError: null, previewMsg: "Preparing preview…", previewFrac: 0 });
    try {
      const inputs = await ensureSources(photos, ticket);
      if (ticket !== seq || !store.getState().open) return;
      const opts: StackOptions = {
        ...ctx.readOptions(),
        output: "jpeg",
        jpegQuality: 0.85,
        processingLongEdge: PREVIEW_WORK_EDGE,
      };
      const result = await ctx.runMerge(inputs, opts, (frac, msg) => {
        if (ticket === seq) store.getState().patch({ previewMsg: msg, previewFrac: frac });
      });
      if (ticket !== seq || !store.getState().open) return;
      setUrl(URL.createObjectURL(result.blob), result.width, result.height);
    } catch (e) {
      if (ticket !== seq || !store.getState().open) return;
      store.getState().patch({ previewError: (e as Error)?.message ?? String(e) });
    } finally {
      if (ticket === seq) store.getState().patch({ previewBusy: false, previewMsg: "" });
    }
  }

  function schedulePreview(immediate = false): void {
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => void computePreview(), immediate ? 0 : 300);
  }

  /** Option setter used by every control in the dialogue: persist + re-preview. */
  const setAndPreview = (key: string, value: unknown): void => {
    ctx.setOption(key, value);
    schedulePreview();
  };

  function close(): void {
    seq++; // orphan any in-flight preview
    if (debounceTimer) clearTimeout(debounceTimer);
    setUrl(null);
    sources = null;
    store.getState().patch({ open: false, photos: [], previewError: null, sourceNote: null, previewBusy: false });
  }

  function openMergeDialog(ids?: string[]): void {
    const photos = ctx.resolvePhotos(ids);
    const err = validateSelection(ctx.readOptions().mode, photos.length);
    if (err) {
      api.ui.notify({ message: err, tone: "error" });
      return;
    }
    // A clear shutter-speed spread reads as a bracket — preselect HDR, the same
    // scent Lightroom picks up. Otherwise the last-used mode stands.
    const suggested = suggestMode(photos.map((p) => p.exif?.shutterSpeed as string | undefined));
    if (suggested && ctx.readOptions().mode !== suggested) ctx.setOption("mode", suggested);
    api.navigation.goTo("library"); // the dialogue host lives in the Library chrome
    store.getState().patch({ open: true, photos, previewError: null, sourceNote: null });
    schedulePreview(true);
  }

  // ── Components ─────────────────────────────────────────────────────────────
  // Progress patches arrive many times a second while a preview computes. Only
  // THIS overlay subscribes to them — a whole-dialogue re-render per tick tears
  // down interactive popovers (a dropdown would close the moment it opened).
  function PreviewOverlay() {
    const { ProgressBar } = api.ui;
    const busy = store((s: DialogState) => s.previewBusy);
    const msg = store((s: DialogState) => s.previewMsg);
    const frac = store((s: DialogState) => s.previewFrac);
    const error = store((s: DialogState) => s.previewError);
    if (busy)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: S.overlayBar }, h(ProgressBar, { value: frac })),
        h("div", { style: S.overlayMsg }, msg || "Computing preview…"),
      );
    if (error)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: { ...S.overlayMsg, color: "var(--color-flag-reject, #e06666)" } }, error),
        h(
          "div",
          { style: S.overlayMsg },
          "You can still merge — the full run uses more resolution and can succeed where the preview fails.",
        ),
      );
    return null;
  }

  function PreviewImage() {
    const url = store((s: DialogState) => s.previewUrl);
    return url
      ? h("img", { src: url, style: S.previewImg, alt: "Merge preview", draggable: false })
      : null;
  }

  function MergeDialog() {
    const { Button, SegmentedControl, Select, Field, Section } = api.ui;
    const { useState, useEffect } = React;
    const photos: CatalogPhoto[] = store((s: DialogState) => s.photos);
    const sourceNote: string | null = store((s: DialogState) => s.sourceNote);
    const runBusy = ctx.isRunBusy();

    const [, setTick] = useState(0);
    useEffect(() => api.settings.onChange(() => setTick((t: number) => t + 1)), []);
    useEffect(() => api.ui.onEscape(close), []);

    const opts = ctx.readOptions();
    const mode = opts.mode;
    const count = photos.length;

    const merge = () => {
      close();
      ctx.commitMerge(mode, photos);
    };

    return h(
      "div",
      {
        style: S.backdrop,
        onClick: (e: MouseEvent) => {
          if (e.target === e.currentTarget) close();
        },
      },
      h(
        "div",
        { style: S.card },
        h("div", { style: S.previewPane }, h(PreviewImage, {}), h(PreviewOverlay, {})),
        h(
          "div",
          { style: S.sidebar },
          h(
            "div",
            { style: S.sideScroll },
            h("div", { style: S.sideTitle }, `${MODE_LABEL[mode]} preview`),
            h("div", { style: S.sideCount }, `${count} photos, in filename order`),
            h(ctx.SelectionStrip, { photos }),
            sourceNote ? h("div", { style: S.error }, sourceNote) : null,
            h(SegmentedControl, {
              value: mode,
              onChange: (v: string) => setAndPreview("mode", v),
              options: [
                { value: "focus", label: "Focus" },
                { value: "hdr", label: "HDR" },
                { value: "pano", label: "Panorama" },
              ],
            }),
            h(Section, { title: "Options" }, ...ctx.renderModeOptions(setAndPreview, count)),
            h(Section, { title: "Output" },
              h(Field, { label: "Format" },
                h(Select, {
                  value: opts.output,
                  onChange: (v: string) => ctx.setOption("output", v), // output format doesn't change the preview
                  options: [
                    { value: "tiff16", label: "16-bit TIFF (best quality)" },
                    { value: "png", label: "PNG (8-bit lossless)" },
                    { value: "jpeg", label: "JPEG (smallest)" },
                  ],
                })),
              h("div", { title: "The size the full merge runs at — the preview always runs small and fast." },
                h(Field, { label: "Working resolution" },
                  h(Select, {
                    value: PROCESSING_PRESETS.find((p) => p.longEdge === opts.processingLongEdge)?.value ?? "4000",
                    onChange: (v: string) => ctx.setOption("processing", v),
                    options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: p.label })),
                  }))),
            ),
            runBusy
              ? h("div", { style: S.error }, "Another merge is still running — Merge is available when it finishes.")
              : null,
          ),
          h(
            "div",
            { style: S.footer },
            h(Button, { full: true, onClick: close }, "Cancel"),
            h(Button, { variant: "primary", full: true, disabled: runBusy, onClick: merge, title: `Run the full-resolution ${MODE_LABEL[mode].toLowerCase()}` }, "Merge"),
          ),
        ),
      ),
    );
  }

  function MergeDialogHost() {
    const open = store((s: DialogState) => s.open);
    if (!open) return null;
    return h(MergeDialog, {});
  }

  return {
    MergeDialogHost,
    openMergeDialog,
    disposeMergeDialog: () => close(),
  };
}
