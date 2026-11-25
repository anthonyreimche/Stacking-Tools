// src/tiff.ts
var T_SHORT = 3;
var T_LONG = 4;
var T_RATIONAL = 5;
function encodeTiffRGB(input) {
  const { width: w, height: h2, bitsPerSample: bps } = input;
  if (w <= 0 || h2 <= 0) throw new Error("TIFF: non-positive dimensions");
  const expected = w * h2 * 3;
  if (input.data.length !== expected)
    throw new Error(
      `TIFF: data length ${input.data.length} != expected ${expected}`
    );
  const bytesPerSample = bps / 8;
  const pixelBytes = expected * bytesPerSample;
  const NUM_ENTRIES = 13;
  const headerSize = 8;
  const ifdSize = 2 + NUM_ENTRIES * 12 + 4;
  const ifdOffset = headerSize;
  let cursor = ifdOffset + ifdSize;
  const bitsPerSampleOff = cursor;
  cursor += 3 * 2;
  const sampleFormatOff = cursor;
  cursor += 3 * 2;
  const xResOff = cursor;
  cursor += 8;
  const yResOff = cursor;
  cursor += 8;
  if (cursor % 2 === 1) cursor += 1;
  const pixelOffset = cursor;
  const total = pixelOffset + pixelBytes;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  dv.setUint16(0, 18761, true);
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);
  const entries = [
    { tag: 256, type: T_LONG, count: 1, value: w },
    // ImageWidth
    { tag: 257, type: T_LONG, count: 1, value: h2 },
    // ImageLength
    { tag: 258, type: T_SHORT, count: 3, value: bitsPerSampleOff },
    // BitsPerSample
    { tag: 259, type: T_SHORT, count: 1, value: 1 },
    // Compression = none
    { tag: 262, type: T_SHORT, count: 1, value: 2 },
    // Photometric = RGB
    { tag: 273, type: T_LONG, count: 1, value: pixelOffset },
    // StripOffsets
    { tag: 277, type: T_SHORT, count: 1, value: 3 },
    // SamplesPerPixel
    { tag: 278, type: T_LONG, count: 1, value: h2 },
    // RowsPerStrip
    { tag: 279, type: T_LONG, count: 1, value: pixelBytes },
    // StripByteCounts
    { tag: 282, type: T_RATIONAL, count: 1, value: xResOff },
    // XResolution
    { tag: 283, type: T_RATIONAL, count: 1, value: yResOff },
    // YResolution
    { tag: 296, type: T_SHORT, count: 1, value: 2 },
    // ResolutionUnit = inch
    { tag: 339, type: T_SHORT, count: 3, value: sampleFormatOff }
    // SampleFormat = uint
  ];
  dv.setUint16(ifdOffset, NUM_ENTRIES, true);
  let p = ifdOffset + 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true);
    dv.setUint16(p + 2, e.type, true);
    dv.setUint32(p + 4, e.count, true);
    if (e.type === T_SHORT && e.count === 1) dv.setUint16(p + 8, e.value, true);
    else dv.setUint32(p + 8, e.value, true);
    p += 12;
  }
  dv.setUint32(p, 0, true);
  for (let i = 0; i < 3; i++) dv.setUint16(bitsPerSampleOff + i * 2, bps, true);
  for (let i = 0; i < 3; i++) dv.setUint16(sampleFormatOff + i * 2, 1, true);
  dv.setUint32(xResOff, 72, true);
  dv.setUint32(xResOff + 4, 1, true);
  dv.setUint32(yResOff, 72, true);
  dv.setUint32(yResOff + 4, 1, true);
  if (bps === 16) new Uint16Array(buf, pixelOffset, expected).set(input.data);
  else new Uint8Array(buf, pixelOffset, expected).set(input.data);
  return buf;
}
function encodeTiffBlob(input) {
  return new Blob([encodeTiffRGB(input)], { type: "image/tiff" });
}

// src/io.ts
var OUTPUT_EXT = {
  tiff16: "tif",
  png: "png",
  jpeg: "jpg"
};
var OUTPUT_MIME = {
  tiff16: "image/tiff",
  png: "image/png",
  jpeg: "image/jpeg"
};

// src/naming.ts
var MODE_SUFFIX = {
  focus: "focus",
  hdr: "hdr",
  pano: "pano"
};
var MODE_LABEL = {
  focus: "Focus stack",
  hdr: "HDR merge",
  pano: "Panorama"
};
function stripExt(name) {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(0, i) : name;
}
function naturalCompare(a, b) {
  return a.localeCompare(b, void 0, { numeric: true, sensitivity: "base" });
}
function naturalSort(names) {
  return [...names].sort(naturalCompare);
}
function outputBaseName(filenames, mode) {
  const bases = naturalSort(filenames).map(stripExt);
  const suffix = MODE_SUFFIX[mode];
  if (bases.length === 0) return `stack_${suffix}`;
  if (bases.length === 1) return `${bases[0]}_${suffix}`;
  const first = bases[0];
  const last = bases[bases.length - 1];
  return `${first}-${last}_${suffix}`;
}
function uniqueFilename(base, ext, taken) {
  const lc = new Set([...taken].map((n) => n.toLowerCase()));
  let candidate = `${base}.${ext}`;
  let i = 2;
  while (lc.has(candidate.toLowerCase())) {
    candidate = `${base}_${i}.${ext}`;
    i++;
  }
  return candidate;
}

// src/catalog-out.ts
function takenNames(api2, folder) {
  const photos = api2.stores.useCatalogStore.getState().photos;
  const taken = /* @__PURE__ */ new Set();
  for (const p of photos) if (p.folder === folder) taken.add(p.filename);
  return taken;
}
async function writeFile(dir, filename, blob) {
  const handle = await dir.getFileHandle(filename, { create: true });
  const writable = await handle.createWritable();
  await writable.write(blob);
  await writable.close();
  return handle;
}
function inheritedExif(src) {
  const e = src.exif ?? {};
  return {
    cameraMake: e.cameraMake,
    cameraModel: e.cameraModel,
    lens: e.lens,
    focalLength: e.focalLength,
    aperture: e.aperture,
    iso: e.iso,
    colorTemperature: e.colorTemperature,
    dateTimeOriginal: e.dateTimeOriginal,
    software: "Safelight Stacking Tools"
  };
}
async function addStackedPhoto(api2, sources, result, mode) {
  const ref = sources[0];
  const dir = ref.directoryHandle;
  if (!dir)
    return {
      ok: false,
      reason: "The source photos have no writable folder handle. Open their folder in the Library, then try again."
    };
  const base = outputBaseName(sources.map((p) => p.filename), mode);
  const ext = OUTPUT_EXT[result.format];
  const filename = uniqueFilename(base, ext, takenNames(api2, ref.folder));
  let handle;
  try {
    handle = await writeFile(dir, filename, result.blob);
  } catch (e) {
    return {
      ok: false,
      reason: `Couldn't write ${filename} to the source folder \u2014 it may be read-only ` + `(e.g. a memory card). ${e?.message ?? ""}`.trim()
    };
  }
  const now = Date.now();
  const relPath = ref.folder ? `${ref.folder}/${filename}` : filename;
  const record = {
    id: crypto.randomUUID(),
    filename,
    relPath,
    folder: ref.folder,
    directoryHandle: dir,
    fileHandle: handle,
    thumbnailBlob: result.thumbnail,
    thumbnailUrl: URL.createObjectURL(result.thumbnail),
    width: result.width,
    height: result.height,
    fileSize: result.blob.size,
    mimeType: OUTPUT_MIME[result.format],
    rating: 0,
    colorLabel: "none",
    flag: "none",
    rotation: 0,
    keywords: [],
    dateCreated: now,
    dateImported: now,
    exif: inheritedExif(ref)
  };
  const afterId = sources[sources.length - 1]?.id;
  await api2.catalog.addPhotos([record], afterId ? { afterId } : void 0);
  return { ok: true, filename, id: record.id };
}

// src/util.ts
function shutterToSeconds(s) {
  if (!s) return null;
  const str = String(s).trim().replace(/\s*s(ec)?$/i, "");
  if (str.includes("/")) {
    const [a, b] = str.split("/");
    const num = Number(a);
    const den = Number(b);
    if (isFinite(num) && isFinite(den) && den !== 0) return num / den;
    return null;
  }
  const v = Number(str);
  return isFinite(v) && v > 0 ? v : null;
}

// src/plan.ts
var DEFAULT_OPTIONS = {
  mode: "focus",
  output: "tiff16",
  // 4000 px long edge by default: float pyramids at modern full sensor
  // resolution (30-60 MP) exceed the wasm 2 GB heap. "Full resolution" stays
  // selectable; the preflight check turns a doomed run into a clear message.
  processingLongEdge: 4e3,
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
  panoMaxCanvasMP: 400
};
var PROCESSING_PRESETS = [
  { value: "full", label: "Full resolution", longEdge: 0 },
  { value: "6000", label: "6000 px", longEdge: 6e3 },
  { value: "4000", label: "4000 px", longEdge: 4e3 },
  { value: "3000", label: "3000 px", longEdge: 3e3 },
  { value: "2000", label: "2000 px", longEdge: 2e3 }
];
var MIN_FRAMES = 2;
function validateSelection(mode, count) {
  if (count < MIN_FRAMES) return `Select at least ${MIN_FRAMES} photos to ${MODE_LABEL[mode].toLowerCase()}.`;
  return null;
}
var NAMED_SKIPS = 3;
function nameList(names) {
  if (names.length <= NAMED_SKIPS) return names.join(", ");
  return `${names.slice(0, NAMED_SKIPS).join(", ")} and ${names.length - NAMED_SKIPS} more`;
}
function summarizeRenders(selected, rendered) {
  const usable = rendered.filter((r) => r.blob !== null);
  const have = new Set(usable.map((r) => r.photo.id));
  const skipped = selected.filter((p) => !have.has(p.id)).map((p) => p.filename);
  const counts = `${usable.length} of ${selected.length}`;
  if (usable.length < MIN_FRAMES) {
    return {
      usable,
      skipped,
      error: `Could not render enough of the selected photos to merge: ${counts} rendered, and a merge needs at least ${MIN_FRAMES}. Skipped: ${nameList(skipped)}.`,
      note: null
    };
  }
  return {
    usable,
    skipped,
    error: null,
    note: skipped.length > 0 ? `Using ${counts} photos; could not render ${nameList(skipped)}.` : null
  };
}
function sourceRenderSettings(longEdge) {
  return {
    format: "image/png",
    pngBitDepth: 16,
    longEdge: longEdge > 0 ? longEdge : null,
    colorSpace: "srgb",
    sharpenAmount: 0,
    includeMetadata: false,
    includeLocation: false
  };
}
function renderSources(exportApi, photos, longEdge, onProgress) {
  return exportApi.renderPhotos(photos, sourceRenderSettings(longEdge), onProgress, { processors: false });
}
var PREVIEW_SOURCE_EDGE = 1600;
var PREVIEW_WORK_EDGE = 1100;
function suggestMode(shutterSpeeds) {
  const secs = shutterSpeeds.map(shutterToSeconds).filter((s) => s != null && s > 0);
  if (secs.length < 2) return null;
  const spread = Math.max(...secs) / Math.min(...secs);
  return spread >= 1.5 ? "hdr" : null;
}
function longEdgeForPreset(value) {
  return PROCESSING_PRESETS.find((p) => p.value === value)?.longEdge ?? 0;
}

// src/merge-dialog.tsx
var S = {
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
  error: { fontSize: "10px", lineHeight: 1.45, color: "var(--color-flag-reject, #e06666)" }
};
function createMergeDialog(ctx) {
  const { api: api2, react: React2 } = ctx;
  const h2 = (type, props, ...children) => React2.createElement(type, props, ...children);
  const store2 = api2.stores.create((set) => ({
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
    patch: (p) => set(p)
  }));
  let seq = 0;
  let debounceTimer = null;
  let sources = null;
  const setUrl = (url, w = 0, h3 = 0) => {
    const prev = store2.getState().previewUrl;
    if (prev) URL.revokeObjectURL(prev);
    store2.getState().patch({ previewUrl: url, previewW: w, previewH: h3 });
  };
  async function ensureSources(photos, ticket) {
    const key = photos.map((p) => p.id).join("|");
    if (sources?.key === key) {
      store2.getState().patch({ sourceNote: sources.note });
      return sources.inputs;
    }
    const rendered = await renderSources(
      api2.export,
      photos,
      PREVIEW_SOURCE_EDGE,
      (p) => {
        if (ticket === seq)
          store2.getState().patch({ previewMsg: `Rendering sources ${p.done}/${p.total}\u2026` });
      }
    );
    const { usable, error, note } = summarizeRenders(photos, rendered);
    if (error) throw new Error(error);
    const inputs = usable.map((r) => ({
      blob: r.blob,
      filename: r.photo.filename,
      shutterSpeed: r.photo.exif?.shutterSpeed,
      aperture: r.photo.exif?.aperture,
      iso: r.photo.exif?.iso,
      focal35: r.photo.exif?.focalLength35mm,
      width: r.width || r.photo.width || 0,
      height: r.height || r.photo.height || 0
    }));
    sources = { key, inputs, note };
    store2.getState().patch({ sourceNote: note });
    return inputs;
  }
  async function computePreview() {
    const ticket = ++seq;
    const { photos, patch } = store2.getState();
    patch({ previewBusy: true, previewError: null, previewMsg: "Preparing preview\u2026", previewFrac: 0 });
    try {
      const inputs = await ensureSources(photos, ticket);
      if (ticket !== seq || !store2.getState().open) return;
      const opts = {
        ...ctx.readOptions(),
        output: "jpeg",
        jpegQuality: 0.85,
        processingLongEdge: PREVIEW_WORK_EDGE
      };
      const result = await ctx.runMerge(inputs, opts, (frac, msg) => {
        if (ticket === seq) store2.getState().patch({ previewMsg: msg, previewFrac: frac });
      });
      if (ticket !== seq || !store2.getState().open) return;
      setUrl(URL.createObjectURL(result.blob), result.width, result.height);
    } catch (e) {
      if (ticket !== seq || !store2.getState().open) return;
      store2.getState().patch({ previewError: e?.message ?? String(e) });
    } finally {
      if (ticket === seq) store2.getState().patch({ previewBusy: false, previewMsg: "" });
    }
  }
  function schedulePreview(immediate = false) {
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => void computePreview(), immediate ? 0 : 300);
  }
  const setAndPreview = (key, value) => {
    ctx.setOption(key, value);
    schedulePreview();
  };
  function close() {
    seq++;
    if (debounceTimer) clearTimeout(debounceTimer);
    setUrl(null);
    sources = null;
    store2.getState().patch({ open: false, photos: [], previewError: null, sourceNote: null, previewBusy: false });
  }
  function openMergeDialog(ids) {
    const photos = ctx.resolvePhotos(ids);
    const err = validateSelection(ctx.readOptions().mode, photos.length);
    if (err) {
      api2.ui.notify({ message: err, tone: "error" });
      return;
    }
    const suggested = suggestMode(photos.map((p) => p.exif?.shutterSpeed));
    if (suggested && ctx.readOptions().mode !== suggested) ctx.setOption("mode", suggested);
    api2.navigation.goTo("library");
    store2.getState().patch({ open: true, photos, previewError: null, sourceNote: null });
    schedulePreview(true);
  }
  function PreviewOverlay() {
    const { ProgressBar } = api2.ui;
    const busy = store2((s) => s.previewBusy);
    const msg = store2((s) => s.previewMsg);
    const frac = store2((s) => s.previewFrac);
    const error = store2((s) => s.previewError);
    if (busy)
      return h2(
        "div",
        { style: S.previewOverlay },
        h2("div", { style: S.overlayBar }, h2(ProgressBar, { value: frac })),
        h2("div", { style: S.overlayMsg }, msg || "Computing preview\u2026")
      );
    if (error)
      return h2(
        "div",
        { style: S.previewOverlay },
        h2("div", { style: { ...S.overlayMsg, color: "var(--color-flag-reject, #e06666)" } }, error),
        h2(
          "div",
          { style: S.overlayMsg },
          "You can still merge \u2014 the full run uses more resolution and can succeed where the preview fails."
        )
      );
    return null;
  }
  function PreviewImage() {
    const url = store2((s) => s.previewUrl);
    return url ? h2("img", { src: url, style: S.previewImg, alt: "Merge preview", draggable: false }) : null;
  }
  function MergeDialog() {
    const { Button, SegmentedControl, Select, Field, Section } = api2.ui;
    const { useState, useEffect } = React2;
    const photos = store2((s) => s.photos);
    const sourceNote = store2((s) => s.sourceNote);
    const runBusy = ctx.isRunBusy();
    const [, setTick] = useState(0);
    useEffect(() => api2.settings.onChange(() => setTick((t) => t + 1)), []);
    useEffect(() => api2.ui.onEscape(close), []);
    const opts = ctx.readOptions();
    const mode = opts.mode;
    const count = photos.length;
    const merge = () => {
      close();
      ctx.commitMerge(mode, photos);
    };
    return h2(
      "div",
      {
        style: S.backdrop,
        onClick: (e) => {
          if (e.target === e.currentTarget) close();
        }
      },
      h2(
        "div",
        { style: S.card },
        h2("div", { style: S.previewPane }, h2(PreviewImage, {}), h2(PreviewOverlay, {})),
        h2(
          "div",
          { style: S.sidebar },
          h2(
            "div",
            { style: S.sideScroll },
            h2("div", { style: S.sideTitle }, `${MODE_LABEL[mode]} preview`),
            h2("div", { style: S.sideCount }, `${count} photos, in filename order`),
            h2(ctx.SelectionStrip, { photos }),
            sourceNote ? h2("div", { style: S.error }, sourceNote) : null,
            h2(SegmentedControl, {
              value: mode,
              onChange: (v) => setAndPreview("mode", v),
              options: [
                { value: "focus", label: "Focus" },
                { value: "hdr", label: "HDR" },
                { value: "pano", label: "Panorama" }
              ]
            }),
            h2(Section, { title: "Options" }, ...ctx.renderModeOptions(setAndPreview, count)),
            h2(
              Section,
              { title: "Output" },
              h2(
                Field,
                { label: "Format" },
                h2(Select, {
                  value: opts.output,
                  onChange: (v) => ctx.setOption("output", v),
                  // output format doesn't change the preview
                  options: [
                    { value: "tiff16", label: "16-bit TIFF (best quality)" },
                    { value: "png", label: "PNG (8-bit lossless)" },
                    { value: "jpeg", label: "JPEG (smallest)" }
                  ]
                })
              ),
              h2(
                "div",
                { title: "The size the full merge runs at \u2014 the preview always runs small and fast." },
                h2(
                  Field,
                  { label: "Working resolution" },
                  h2(Select, {
                    value: PROCESSING_PRESETS.find((p) => p.longEdge === opts.processingLongEdge)?.value ?? "4000",
                    onChange: (v) => ctx.setOption("processing", v),
                    options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: p.label }))
                  })
                )
              )
            ),
            runBusy ? h2("div", { style: S.error }, "Another merge is still running \u2014 Merge is available when it finishes.") : null
          ),
          h2(
            "div",
            { style: S.footer },
            h2(Button, { full: true, onClick: close }, "Cancel"),
            h2(Button, { variant: "primary", full: true, disabled: runBusy, onClick: merge, title: `Run the full-resolution ${MODE_LABEL[mode].toLowerCase()}` }, "Merge")
          )
        )
      )
    );
  }
  function MergeDialogHost() {
    const open = store2((s) => s.open);
    if (!open) return null;
    return h2(MergeDialog, {});
  }
  return {
    MergeDialogHost,
    openMergeDialog,
    disposeMergeDialog: () => close()
  };
}

// src/index.tsx
var ID = "com.safelight.stacking-tools";
var api = null;
var React = null;
function h(type, props, ...children) {
  return React.createElement(type, props, ...children);
}
var cat = () => api.stores.useCatalogStore;
var store = null;
var mergeDialog = null;
var worker = null;
function getWorker() {
  if (!worker) worker = new Worker(api.assetUrl("dist/worker.js"));
  return worker;
}
function recycleWorker() {
  worker?.terminate();
  worker = null;
}
function runInWorker(inputs, opts, onProgress) {
  return new Promise((resolve, reject) => {
    const w = getWorker();
    const strips = [];
    const onMessage = (e) => {
      const m = e.data;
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
        onProgress(0.97, "Encoding output\u2026");
        assembleStrips(strips, m.width, m.height, opts).then(resolve, reject);
      } else reject(new Error(m.message));
    };
    const onError = (e) => {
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
    const msg = {
      type: "run",
      vendorUrl: api.assetUrl("dist/vendor/opencv.js"),
      inputs,
      opts
    };
    w.postMessage(msg);
  });
}
var workerTail = Promise.resolve();
function enqueueMerge(job) {
  const next = workerTail.then(job, job);
  workerTail = next.catch(() => void 0);
  return next;
}
var CANVAS_ENCODE_MAX_PX = 6e7;
async function assembleStrips(strips, width, height, opts) {
  const full = new Uint16Array(width * height * 3);
  for (const s of strips) full.set(s.data, s.y * width * 3);
  const thumbnail = thumbnailFromRGB16(full, width, height);
  let format = opts.output;
  if (format !== "tiff16" && width * height > CANVAS_ENCODE_MAX_PX) format = "tiff16";
  let blob;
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
      quality: opts.jpegQuality
    });
  }
  return { blob, width, height, format, thumbnail: await thumbnail };
}
async function thumbnailFromRGB16(rgb16, width, height, maxSize = 768) {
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
function readOptions() {
  const g = (k, d) => api.settings.get(k, d);
  return {
    mode: g("mode", DEFAULT_OPTIONS.mode),
    output: g("output", DEFAULT_OPTIONS.output),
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
    panoMaxCanvasMP: DEFAULT_OPTIONS.panoMaxCanvasMP
  };
}
var runNotice = null;
function noteProgress(message, progress) {
  if (runNotice) runNotice.update({ message, progress });
  else runNotice = api.ui.notify({ message, progress });
}
function noteResult(message, tone) {
  runNotice?.close();
  runNotice = null;
  api.ui.notify({ message, tone });
}
async function run(mode, photos) {
  const rs = store.getState();
  if (rs.busy) {
    api.ui.notify({ message: "Stacking Tools is already working on a merge.", tone: "error" });
    return;
  }
  api.settings.set("mode", mode);
  const c = cat().getState();
  const selected = photos ?? selectionPhotos(c.photos, c.selectedIds);
  const err = validateSelection(mode, selected.length);
  if (err) {
    rs.setStatus(err, "error");
    api.ui.notify({ message: err, tone: "error" });
    return;
  }
  const opts = { ...readOptions(), mode };
  const progress = (frac, msg) => {
    store.getState().setProgress({ frac, msg });
    noteProgress(`${MODE_LABEL[mode]} \u2014 ${msg}`, frac);
  };
  rs.setBusy(true);
  rs.setStatus("", "idle");
  progress(0, "Preparing\u2026");
  try {
    progress(5e-3, "Rendering source photos\u2026");
    const rendered = await renderSources(
      api.export,
      selected,
      opts.processingLongEdge,
      (p) => progress(5e-3 + 0.015 * (p.total ? p.done / p.total : 0), `Rendering ${p.done}/${p.total}`)
    );
    const { usable, error, note } = summarizeRenders(selected, rendered);
    if (error) throw new Error(error);
    const sourcePhotos = usable.map((r) => r.photo);
    const inputs = usable.map((r) => ({
      blob: r.blob,
      filename: r.photo.filename,
      shutterSpeed: r.photo.exif?.shutterSpeed,
      aperture: r.photo.exif?.aperture,
      iso: r.photo.exif?.iso,
      focal35: r.photo.exif?.focalLength35mm,
      width: r.width || r.photo.width || 0,
      height: r.height || r.photo.height || 0
    }));
    const result = await enqueueMerge(() => runInWorker(inputs, opts, progress));
    const added = await addStackedPhoto(api, sourcePhotos, result, mode);
    if (!added.ok) throw new Error(added.reason ?? "Failed to save the result.");
    if (added.id) {
      cat().getState().select(added.id);
      cat().getState().setActivePhoto(added.id);
    }
    const saved = `${MODE_LABEL[mode]} saved as ${added.filename}.`;
    store.getState().setStatus(note ? `${saved} ${note}` : saved, "ok");
    if (note) noteResult(`${saved} ${note}`, "warning");
    else noteResult(saved, "success");
  } catch (e) {
    const msg = e?.message ?? String(e);
    store.getState().setStatus(msg, "error");
    noteResult(`${MODE_LABEL[mode]} failed: ${msg}`, "error");
    recycleWorker();
  } finally {
    const s = store.getState();
    s.setBusy(false);
    s.setProgress(null);
  }
}
var S2 = {
  strip: { display: "flex", gap: "4px", flexWrap: "wrap" },
  thumb: { width: "44px", height: "44px", borderRadius: "3px", overflow: "hidden", background: "var(--color-surface-3)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 },
  thumbImg: { width: "100%", height: "100%", objectFit: "cover", display: "block" },
  thumbMore: { width: "44px", height: "44px", borderRadius: "3px", background: "var(--color-surface-2)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "10px", color: "var(--color-text-secondary)", flexShrink: 0 }
};
var STRIP_MAX = 12;
function selectionPhotos(photos, selectedIds) {
  return photos.filter((p) => selectedIds.has(p.id)).sort((a, b) => a.filename.localeCompare(b.filename, void 0, { numeric: true, sensitivity: "base" }));
}
function SelectionStrip({ photos }) {
  const shown = photos.slice(0, STRIP_MAX);
  const extra = photos.length - shown.length;
  return h(
    "div",
    { style: S2.strip },
    ...shown.map(
      (p) => h(
        "div",
        { key: p.id, style: S2.thumb, title: p.filename },
        p.thumbnailUrl ? h("img", { src: p.thumbnailUrl, style: S2.thumbImg, draggable: false, alt: p.filename }) : h("span", { style: { fontSize: "14px", color: "var(--color-text-muted)" } }, "\u25A2")
      )
    ),
    extra > 0 ? h("div", { style: S2.thumbMore, title: `${extra} more` }, `+${extra}`) : null
  );
}
function modeOptionFields(set, selCount) {
  const { SegmentedControl, Select, Toggle, Field } = api.ui;
  const field = (key, label, tip, control) => h("div", { key, title: tip ?? void 0 }, h(Field, { label }, control));
  const opts = readOptions();
  const mode = opts.mode;
  if (mode === "focus")
    return [
      field(
        "fa",
        "Auto-align frames",
        "Register each slice to its neighbour (shift, rotation, focus-breathing scale) and match its brightness to the reference frame.",
        h(Toggle, { checked: opts.focusAlign, onChange: (v) => set("focusAlign", v) })
      ),
      field(
        "fm",
        "Method",
        null,
        h(SegmentedControl, {
          value: opts.focusMethod,
          size: "sm",
          onChange: (v) => set("focusMethod", v),
          options: [
            { value: "detail", label: "Detail", title: "Max-contrast pyramid fusion \u2014 sharpest, most detail" },
            { value: "smooth", label: "Smooth", title: "Contrast-weighted average \u2014 calmer on noise" }
          ]
        })
      )
    ];
  if (mode === "hdr")
    return [
      field(
        "ha",
        "Auto-align frames",
        "Align handheld brackets across exposures.",
        h(Toggle, { checked: opts.hdrAlign, onChange: (v) => set("hdrAlign", v) })
      ),
      field(
        "hd",
        "Deghost",
        "Where subjects moved between frames, use the reference exposure instead \u2014 stops ghosting in handheld brackets.",
        h(SegmentedControl, {
          value: opts.hdrDeghost,
          size: "sm",
          onChange: (v) => set("hdrDeghost", v),
          options: [
            { value: "off", label: "Off" },
            { value: "low", label: "Low" },
            { value: "medium", label: "Med" },
            { value: "high", label: "High" }
          ]
        })
      ),
      field(
        "hm",
        "Method",
        null,
        h(SegmentedControl, {
          value: opts.hdrMethod,
          size: "sm",
          onChange: (v) => set("hdrMethod", v),
          options: [
            { value: "fusion", label: "Exposure fusion", title: "Mertens fusion \u2014 ready to use, no tone mapping (recommended)" },
            { value: "radiance", label: "Radiance", title: "Debevec radiance map + tone mapping \u2014 needs EXIF shutter speeds" }
          ]
        })
      ),
      opts.hdrMethod === "radiance" ? field(
        "ht",
        "Tone mapping",
        null,
        h(Select, {
          value: opts.hdrTonemap,
          onChange: (v) => set("hdrTonemap", v),
          options: [
            { value: "reinhard", label: "Photographic (natural)" },
            { value: "drago", label: "Drago (logarithmic)" },
            { value: "mantiuk", label: "Mantiuk (contrast)" }
          ]
        })
      ) : null
    ];
  const planarActive = opts.panoProjection === "planar" || opts.panoProjection === "auto" && selCount > 0 && selCount < 3;
  return [
    field(
      "pp",
      "Projection",
      "Cylindrical for a swept row of shots; planar keeps straight lines straight for 2-frame architectural pairs.",
      h(Select, {
        value: opts.panoProjection,
        onChange: (v) => set("panoProjection", v),
        options: [
          { value: "auto", label: "Auto (cylindrical for 3+ frames)" },
          { value: "cylindrical", label: "Cylindrical" },
          { value: "planar", label: "Planar" }
        ]
      })
    ),
    field(
      "ps",
      "Straighten horizon",
      "Level the camera track (wave correction).",
      h(Toggle, { checked: opts.panoStraighten, onChange: (v) => set("panoStraighten", v) })
    ),
    field(
      "psm",
      "Deghost",
      "Give every pixel to a single frame, cut where neighbours agree best \u2014 removes the ghosting a cross-fade leaves in overlaps (parallax, moving subjects), but can reveal small brightness differences along the cuts.",
      h(Toggle, { checked: opts.panoSeams, onChange: (v) => set("panoSeams", v) })
    ),
    planarActive ? field(
      "pb",
      "Blend",
      null,
      h(SegmentedControl, {
        value: opts.panoBlend,
        size: "sm",
        onChange: (v) => set("panoBlend", v),
        options: [
          { value: "multiband", label: "Multi-band", title: "Seamless multi-resolution blend (recommended)" },
          { value: "feather", label: "Feather", title: "Faster distance-weighted blend" }
        ]
      })
    ) : null,
    field(
      "pf",
      "Feature matching",
      "How many alignment features to detect. Raise it for low-texture scenes that fail to match.",
      h(Select, {
        value: opts.featureDensity,
        onChange: (v) => set("featureDensity", v),
        options: [
          { value: "normal", label: "Normal (fast)" },
          { value: "high", label: "High \u2014 low-texture scenes" },
          { value: "veryhigh", label: "Very high \u2014 difficult scenes, slow" }
        ]
      })
    )
  ];
}
function activate(_api) {
  api = _api;
  React = api.react;
  store = api.stores.create((set) => ({
    busy: false,
    progress: null,
    status: "",
    statusKind: "idle",
    setBusy: (busy) => set({ busy }),
    setProgress: (progress) => set({ progress }),
    setStatus: (status, statusKind) => set({ status, statusKind })
  }));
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
    runMerge: (inputs, opts, onProgress) => enqueueMerge(() => runInWorker(inputs, opts, onProgress)),
    commitMerge: (mode, photos) => void run(mode, photos),
    isRunBusy: () => store.getState().busy,
    SelectionStrip,
    renderModeOptions: modeOptionFields
  });
  api.registerSlot({
    id: `${ID}.merge-dialog`,
    slot: "library-toolbar",
    component: mergeDialog.MergeDialogHost,
    order: 200
  });
  api.registerGridMenuItem({
    id: `${ID}.merge`,
    label: (ids) => `Merge ${ids.length} photos\u2026`,
    enabled: (ids) => ids.length >= 2,
    onClick: (ids) => mergeDialog?.openMergeDialog(ids)
  });
  api.registerKeybinding({
    id: `${ID}.run`,
    label: "Merge selected photos (preview)",
    category: "Library",
    defaultCombo: "Ctrl+Shift+K",
    handler: () => mergeDialog?.openMergeDialog()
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
          { value: "jpeg", label: "JPEG (smallest)" }
        ]
      },
      {
        key: "processing",
        label: "Working resolution",
        type: "select",
        default: "4000",
        hint: "The size merges run at. Full resolution needs the most memory; doomed runs are refused with a suggestion.",
        options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: p.label }))
      },
      {
        key: "focusAlign",
        label: "Focus: auto-align frames",
        type: "boolean",
        default: DEFAULT_OPTIONS.focusAlign,
        hint: "Correct the slight scale/shift (focus breathing) between focus-bracketed frames."
      },
      {
        key: "hdrAlign",
        label: "HDR: auto-align frames",
        type: "boolean",
        default: DEFAULT_OPTIONS.hdrAlign,
        hint: "Align handheld exposure brackets before merging."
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
          { value: "high", label: "High" }
        ]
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
          { value: "planar", label: "Planar" }
        ]
      },
      {
        key: "panoStraighten",
        label: "Panorama: straighten horizon",
        type: "boolean",
        default: DEFAULT_OPTIONS.panoStraighten,
        hint: "Removes the vertical drift a handheld sweep accumulates."
      },
      {
        key: "panoSeams",
        label: "Panorama: deghost",
        type: "boolean",
        default: DEFAULT_OPTIONS.panoSeams,
        hint: "Each pixel comes from exactly one frame, cut along the best-matching path \u2014 removes parallax and motion ghosts, but can reveal small brightness differences along the cuts."
      },
      {
        key: "panoBlend",
        label: "Panorama: blend (planar projection)",
        type: "select",
        default: DEFAULT_OPTIONS.panoBlend,
        hint: "Multi-band gives seamless results; feather is faster.",
        options: [
          { value: "multiband", label: "Multi-band (seamless)" },
          { value: "feather", label: "Feather (fast)" }
        ]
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
          { value: "veryhigh", label: "Very high (slow)" }
        ]
      }
    ]
  });
}
function deactivate() {
  runNotice = null;
  mergeDialog?.disposeMergeDialog();
  mergeDialog = null;
  worker?.terminate();
  worker = null;
}
export {
  activate,
  deactivate
};
