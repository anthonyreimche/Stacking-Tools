// Merge preview dialogue: pick frames, see a fast low-resolution merge of them
// immediately, tune the options against that live preview, then commit the
// full-resolution merge as a background run.
//
// The dialogue is the content of a core window (api.registerWindow), which owns
// the scrim, titlebar, close button, Escape and size. Styled with inline styles +
// theme CSS vars — runtime-loaded bundles aren't Tailwind-scanned. The photo set
// is LOCKED when the dialogue opens; changing the grid selection mid-preview
// doesn't change what merges.
//
// Preview pipeline: sources render once per open at PREVIEW_SOURCE_EDGE through
// the normal develop pipeline, then every option change re-runs the merge in the
// shared worker at PREVIEW_WORK_EDGE (seconds, not minutes). A sequence ticket
// drops stale results; option changes while a preview is computing re-queue.

import type { ReactElement, ReactNode } from "react";
import type { SafelightAPI, CatalogPhoto } from "./safelight.ts";
import type { StackInput, StackResult } from "./pipeline.ts";
import {
  PREVIEW_SOURCE_EDGE,
  PREVIEW_WORK_EDGE,
  suggestMode,
  validateSelection,
  summarizeRenders,
  renderSources,
  stackInputs,
  PROCESSING_PRESETS,
  type StackOptions,
} from "./plan.ts";
import type { StackMode } from "./naming.ts";
import { MODE_TEXT, say, type Translate } from "./messages.ts";
import { h } from "./h.ts";

type CSS = { [k: string]: string | number };

export interface MergeDialogContext {
  api: SafelightAPI;
  /** The app's React instance (api.react). */
  react: SafelightAPI["react"];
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
  /** Call `listener` whenever isRunBusy() changes; returns the unsubscribe. */
  onRunBusyChange(listener: () => void): () => void;
  /** Selection thumbnail strip. */
  SelectionStrip: (props: { photos: CatalogPhoto[] }) => ReactElement;
  /** Per-mode option fields, in the language `t` speaks. */
  renderModeOptions(set: (k: string, v: unknown) => void, selCount: number, t: Translate): ReactNode[];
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
  root: { display: "flex", flex: 1, minHeight: 0, minWidth: 0 },
  previewPane: { flex: 1, minWidth: 0, display: "flex", alignItems: "center", justifyContent: "center", position: "relative", background: "var(--color-surface-0)" },
  previewImg: { maxWidth: "100%", maxHeight: "100%", objectFit: "contain", display: "block" },
  previewOverlay: { position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "10px", background: "color-mix(in srgb, var(--color-surface-0) 70%, transparent)", padding: "24px", textAlign: "center" },
  overlayMsg: { maxWidth: "360px", lineHeight: 1.5 },
  overlayBar: { width: "240px" },
  sidebar: { width: "280px", flexShrink: 0, display: "flex", flexDirection: "column", borderLeft: "1px solid var(--color-border)" },
  // Not a flex column itself: its flex items would shrink to fit the window, and
  // the mode switch (overflow hidden) would give up its height first.
  sideScroll: { flex: 1, minHeight: 0, overflowY: "auto", padding: "12px" },
  footer: { display: "flex", gap: "8px", padding: "12px", borderTop: "1px solid var(--color-border)" },
};

export const MERGE_WINDOW_ID = "com.safelight.stacking-tools.merge";

export interface MergeDialogHandle {
  /** The merge window's content (api.registerWindow). */
  MergeWindowContent: () => ReactElement;
  /** Open for the given photo ids (or the current selection). */
  openMergeDialog(ids?: string[]): void;
  /** Drop any object URL and pending preview (extension deactivate). */
  disposeMergeDialog(): void;
}

export function createMergeDialog(ctx: MergeDialogContext): MergeDialogHandle {
  const { api, react: React } = ctx;

  const store = api.stores.create<DialogState>((set) => ({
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
          store.getState().patch({ previewMsg: say("Rendering sources {done}/{total}…", { done: p.done, total: p.total }) });
      },
    );
    const { usable, error, note } = summarizeRenders(photos, rendered);
    if (error) throw new Error(error);
    const inputs = stackInputs(usable, (exif) => api.library.shutterSeconds(exif));
    sources = { key, inputs, note };
    store.getState().patch({ sourceNote: note });
    return inputs;
  }

  async function computePreview(): Promise<void> {
    const ticket = ++seq;
    const { photos, patch } = store.getState();
    patch({ previewBusy: true, previewError: null, previewMsg: say("Preparing preview…"), previewFrac: 0 });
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

  function cleanup(): void {
    seq++; // orphan any in-flight preview
    if (debounceTimer) clearTimeout(debounceTimer);
    setUrl(null);
    sources = null;
    store.getState().patch({ open: false, photos: [], previewError: null, sourceNote: null, previewBusy: false });
  }

  function close(): void {
    api.windows.close(MERGE_WINDOW_ID);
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
    const suggested = suggestMode(photos.map((p) => api.library.shutterSeconds(p.exif)));
    if (suggested && ctx.readOptions().mode !== suggested) ctx.setOption("mode", suggested);
    store.getState().patch({ open: true, photos, previewError: null, sourceNote: null });
    api.windows.open(MERGE_WINDOW_ID);
    schedulePreview(true);
  }

  // ── Components ─────────────────────────────────────────────────────────────
  // Progress patches arrive many times a second while a preview computes. Only
  // THIS overlay subscribes to them — a whole-dialogue re-render per tick tears
  // down interactive popovers (a dropdown would close the moment it opened).
  function PreviewOverlay() {
    const { ProgressBar, Text } = api.ui;
    const t = api.i18n.useT();
    const busy = store((s) => s.previewBusy);
    const msg = store((s) => s.previewMsg);
    const frac = store((s) => s.previewFrac);
    const error = store((s) => s.previewError);
    if (busy)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: S.overlayBar }, h(ProgressBar, { value: frac })),
        h("div", { style: S.overlayMsg }, h(Text, { role: "status" }, msg || t("Computing preview…"))),
      );
    if (error)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: S.overlayMsg }, h(Text, { tone: "danger", role: "alert", selectable: true }, error)),
      );
    return null;
  }

  function PreviewImage() {
    const url = store((s) => s.previewUrl);
    const t = api.i18n.useT();
    return url
      ? h("img", { src: url, style: S.previewImg, alt: t("Merge preview"), draggable: false })
      : null;
  }

  function MergeWindowContent() {
    const { Button, SegmentedControl, Select, Field, Section, Callout, Stack } = api.ui;
    const { useState, useEffect } = React;
    const t = api.i18n.useT();
    const photos = store((s) => s.photos);
    const sourceNote = store((s) => s.sourceNote);
    const previewError = store((s) => s.previewError);
    const runBusy = ctx.isRunBusy();

    const [, setTick] = useState(0);
    useEffect(() => api.settings.onChange(() => setTick((t) => t + 1)), []);
    useEffect(() => ctx.onRunBusyChange(() => setTick((t) => t + 1)), []);
    // Development builds mount the content twice; only a real close (the
    // titlebar ✕, Escape, a click outside, Cancel or Merge) drops the preview.
    useEffect(() => () => {
      if (!api.windows.isOpen(MERGE_WINDOW_ID)) cleanup();
    }, []);

    const opts = ctx.readOptions();
    const mode = opts.mode;
    const count = photos.length;
    const run = t(MODE_TEXT[mode].run);

    const merge = () => {
      close();
      ctx.commitMerge(mode, photos);
    };

    return h(
      "div",
      { style: S.root },
      h("div", { style: S.previewPane }, h(PreviewImage, {}), h(PreviewOverlay, {})),
      h(
        "div",
        { style: S.sidebar },
        h(
          "div",
          { style: S.sideScroll },
          h(Stack, { gap: 10 },
            h(Section, { title: t("{count} photos", { count }) }, h(ctx.SelectionStrip, { photos })),
            sourceNote ? h(Callout, { tone: "warning" }, sourceNote) : null,
            h(SegmentedControl, {
              value: mode,
              onChange: (v: string) => setAndPreview("mode", v),
              options: [
                { value: "focus", label: t("Focus") },
                { value: "hdr", label: "HDR" },
                { value: "pano", label: t("Panorama") },
              ],
            }),
            h(Section, { title: t("Options") }, ...ctx.renderModeOptions(setAndPreview, count, t)),
            h(Section, { title: t("Output") },
              h(Field, { label: t("Format") },
                h(Select, {
                  value: opts.output,
                  onChange: (v: string) => ctx.setOption("output", v), // output format doesn't change the preview
                  options: [
                    { value: "tiff16", label: t("16-bit TIFF (best quality)") },
                    { value: "png", label: t("PNG (8-bit lossless)") },
                    { value: "jpeg", label: t("JPEG (smallest)") },
                  ],
                })),
              h(Field, { label: t("Working resolution") },
                h(Select, {
                  title: t("The size the full merge runs at — the preview always runs small and fast."),
                  value: PROCESSING_PRESETS.find((p) => p.longEdge === opts.processingLongEdge)?.value ?? "4000",
                  onChange: (v: string) => ctx.setOption("processing", v),
                  options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: t(p.label) })),
                })),
            ),
            runBusy
              ? h(Callout, { tone: "info", role: "status" }, t("Another merge is still running — Merge is available when it finishes."))
              : null,
          ),
        ),
        h(
          "div",
          { style: S.footer },
          h(Button, { full: true, onClick: close }, t("Cancel")),
          h(Button, {
            variant: "primary",
            full: true,
            disabled: runBusy,
            onClick: merge,
            title: previewError ? t(MODE_TEXT[mode].runAfterFailure) : run,
          }, t("Merge")),
        ),
      ),
    );
  }

  return {
    MergeWindowContent,
    openMergeDialog,
    disposeMergeDialog: cleanup,
  };
}
