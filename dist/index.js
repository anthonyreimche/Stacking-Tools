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

// src/messages.ts
var fill = (text, values) => text.replace(/\{(\w+)\}/g, (token, name) => values?.[name] === void 0 ? token : String(values[name]));
var english = (key, values) => fill(key, values);
var translate = english;
function say(key, values) {
  return translate(key, values);
}
function setTranslation(t) {
  translate = t ?? english;
}
var MODE_TEXT = {
  focus: {
    name: "Focus stack",
    tooFew: "Select at least {count} photos for the focus stack.",
    saved: "Focus stack saved as {filename}.",
    failed: "Focus stack failed: {reason}",
    tooBig: "This focus stack needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This focus stack needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution focus stack",
    runAfterFailure: "Run the full-resolution focus stack \u2014 it uses more resolution and can succeed where the preview failed"
  },
  hdr: {
    name: "HDR merge",
    tooFew: "Select at least {count} photos for the HDR merge.",
    saved: "HDR merge saved as {filename}.",
    failed: "HDR merge failed: {reason}",
    tooBig: "This HDR merge needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This HDR merge needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution HDR merge",
    runAfterFailure: "Run the full-resolution HDR merge \u2014 it uses more resolution and can succeed where the preview failed"
  },
  pano: {
    name: "Panorama",
    tooFew: "Select at least {count} photos for the panorama.",
    saved: "Panorama saved as {filename}.",
    failed: "Panorama failed: {reason}",
    tooBig: "This panorama needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This panorama needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution panorama",
    runAfterFailure: "Run the full-resolution panorama \u2014 it uses more resolution and can succeed where the preview failed"
  }
};
var MESSAGES = [
  // The run and the preview, on the main thread
  "{mode} \u2014 {step}",
  "Stacking Tools is already working on a merge.",
  "Preparing\u2026",
  "Rendering source photos\u2026",
  "Rendering {done}/{total}",
  "Rendering sources {done}/{total}\u2026",
  "Preparing preview\u2026",
  "Failed to save the result.",
  "The processing worker failed to start.",
  "{names} and {count} more",
  "Could not render enough of the selected photos to merge: {rendered} of {total} rendered, and a merge needs at least {min}. Skipped: {names}.",
  "Using {rendered} of {total} photos; could not render {names}.",
  "Used the camera's preview, as Safelight can't open the RAW yet: {names}.",
  "Used a backup decoder, as the usual one failed, so colours and detail may differ: {names}.",
  "Used a smaller version, as the whole photo is too large for this computer: {names}.",
  "Used what could be read, as the file is cut short on disk: {names}.",
  "Not made from the whole photo: {names}.",
  "The source photos have no writable folder handle. Open their folder in the Library, then try again.",
  "Couldn't write {filename} to the source folder \u2014 it may be read-only (e.g. a memory card). {reason}",
  // The worker's steps
  "Loading image engine (first run)\u2026",
  "Decoding sources\u2026",
  "Decoding {done}/{total}",
  "Encoding output\u2026",
  "Done",
  "Aligning and fusing\u2026",
  "Some frames could not be auto-aligned \u2014 used as shot",
  "{count} frame(s) couldn't be aligned \u2014 used as shot",
  "Fusing frame {done}/{total}",
  "Weighting frame {done}/{total}",
  "Aligning exposures\u2026",
  "Removing ghosts\u2026",
  "Recovering radiance\u2026",
  "Fusing exposures\u2026",
  "Finishing\u2026",
  "Detecting overlaps\u2026",
  "Matching frames\u2026",
  "Matching {done}/{total}",
  "Refining alignment\u2026",
  "Alignment is approximate \u2014 expect soft overlaps",
  "Balancing exposure\u2026",
  "Matching exposures\u2026",
  "Finding seams\u2026",
  "Blending {done}/{total}",
  "Collapsing blend\u2026",
  "Assembling\u2026",
  // The worker's errors
  "Ran out of processing memory. Lower the Working resolution in the Stacking panel (Output section) and try again.",
  "Focus stacking needs at least 2 photos.",
  "HDR merge needs at least 2 photos.",
  "Panorama stitching needs at least 2 photos.",
  "Couldn't find enough overlap between image {first} and {second}. Ensure the photos are in order and overlap by ~30%.",
  "Couldn't find enough overlap between image {first} and {second}. Ensure the photos overlap by ~30% and are a single left-to-right row. Raising Feature matching may help low-texture scenes.",
  "Stitch failed: degenerate alignment produced an invalid canvas.",
  "Stitch failed: frames barely overlap vertically after alignment.",
  "Panorama canvas would be {size} MP (limit {limit} MP). Lower the processing size or select fewer frames.",
  "After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Try the Feather blend, or a lower Working resolution.",
  "After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Lower the Working resolution and try again.",
  "This panorama would be {width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.",
  "This panorama would be ~{width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.",
  ...Object.values(MODE_TEXT).flatMap((text) => Object.values(text))
];
function templates(t) {
  return Object.fromEntries(MESSAGES.map((key) => [key, t(key)]));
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
      reason: say("The source photos have no writable folder handle. Open their folder in the Library, then try again.")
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
      reason: say("Couldn't write {filename} to the source folder \u2014 it may be read-only (e.g. a memory card). {reason}", {
        filename,
        reason: e?.message ?? ""
      }).trim()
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
function isExposureBracket(seconds) {
  const secs = seconds.filter((s) => s != null && isFinite(s) && s > 0);
  if (secs.length < 2) return false;
  return Math.max(...secs) / Math.min(...secs) >= 1.5;
}

// src/plan.ts
var DEFAULT_OPTIONS = {
  mode: "focus",
  output: "tiff16",
  // 4000 px long edge by default: float pyramids at modern full sensor
  // resolution (30-60 MP) exceed the 1 GB wasm heap. "Full resolution" stays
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
  if (count < MIN_FRAMES) return say(MODE_TEXT[mode].tooFew, { count: MIN_FRAMES });
  return null;
}
var NAMED_SKIPS = 3;
function nameList(names) {
  if (names.length <= NAMED_SKIPS) return names.join(", ");
  return say("{names} and {count} more", { names: names.slice(0, NAMED_SKIPS).join(", "), count: names.length - NAMED_SKIPS });
}
function standInNote(kind, names) {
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
function summarizeRenders(selected, rendered) {
  const usable = rendered.filter((r) => r.blob !== null);
  const have = new Set(usable.map((r) => r.photo.id));
  const skipped = selected.filter((p) => !have.has(p.id)).map((p) => p.filename);
  const reasons = [...new Set(rendered.flatMap((r) => r.blob === null && r.failure ? [r.failure] : []))];
  if (usable.length < MIN_FRAMES) {
    return {
      usable,
      skipped,
      error: [
        say(
          "Could not render enough of the selected photos to merge: {rendered} of {total} rendered, and a merge needs at least {min}. Skipped: {names}.",
          { rendered: usable.length, total: selected.length, min: MIN_FRAMES, names: nameList(skipped) }
        ),
        ...reasons
      ].join(" "),
      note: null
    };
  }
  const notes = [];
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
function stackInputs(usable, shutterSeconds) {
  return usable.map((r) => ({
    blob: r.blob,
    filename: r.photo.filename,
    shutterSeconds: shutterSeconds(r.photo.exif) ?? void 0,
    aperture: r.photo.exif.aperture,
    iso: r.photo.exif.iso,
    focal35: r.photo.exif.focalLength35mm,
    width: r.width || r.photo.width || 0,
    height: r.height || r.photo.height || 0
  }));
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
function suggestMode(shutterSeconds) {
  return isExposureBracket(shutterSeconds) ? "hdr" : null;
}
function longEdgeForPreset(value) {
  return PROCESSING_PRESETS.find((p) => p.value === value)?.longEdge ?? 0;
}

// src/turn.ts
function turnClockwise(rgb16, width, height) {
  const out = new Uint16Array(rgb16.length);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const from = (y * width + x) * 3;
      const to = (x * height + (height - 1 - y)) * 3;
      out[to] = rgb16[from];
      out[to + 1] = rgb16[from + 1];
      out[to + 2] = rgb16[from + 2];
    }
  return { data: out, width: height, height: width };
}

// src/h.ts
var React;
function setReact(react) {
  React = react;
}
function h(type, props, ...children) {
  return React.createElement(type, props, ...children);
}

// src/merge-dialog.tsx
var S = {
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
  footer: { display: "flex", gap: "8px", padding: "12px", borderTop: "1px solid var(--color-border)" }
};
var MERGE_WINDOW_ID = "com.safelight.stacking-tools.merge";
function createMergeDialog(ctx) {
  const { api: api2, react: React2 } = ctx;
  const store = api2.stores.create((set) => ({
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
  const setUrl = (url, w = 0, h2 = 0) => {
    const prev = store.getState().previewUrl;
    if (prev) URL.revokeObjectURL(prev);
    store.getState().patch({ previewUrl: url, previewW: w, previewH: h2 });
  };
  async function ensureSources(photos, ticket) {
    const key = photos.map((p) => p.id).join("|");
    if (sources?.key === key) {
      store.getState().patch({ sourceNote: sources.note });
      return sources.inputs;
    }
    const rendered = await renderSources(
      api2.export,
      photos,
      PREVIEW_SOURCE_EDGE,
      (p) => {
        if (ticket === seq)
          store.getState().patch({ previewMsg: say("Rendering sources {done}/{total}\u2026", { done: p.done, total: p.total }) });
      }
    );
    const { usable, error, note } = summarizeRenders(photos, rendered);
    if (error) throw new Error(error);
    const inputs = stackInputs(usable, (exif) => api2.library.shutterSeconds(exif));
    sources = { key, inputs, note };
    store.getState().patch({ sourceNote: note });
    return inputs;
  }
  async function computePreview() {
    const ticket = ++seq;
    const { photos, patch } = store.getState();
    patch({ previewBusy: true, previewError: null, previewMsg: say("Preparing preview\u2026"), previewFrac: 0 });
    try {
      const inputs = await ensureSources(photos, ticket);
      if (ticket !== seq || !store.getState().open) return;
      const opts = {
        ...ctx.readOptions(),
        output: "jpeg",
        jpegQuality: 0.85,
        processingLongEdge: PREVIEW_WORK_EDGE
      };
      const result = await ctx.runMerge(inputs, opts, (frac, msg) => {
        if (ticket === seq) store.getState().patch({ previewMsg: msg, previewFrac: frac });
      });
      if (ticket !== seq || !store.getState().open) return;
      setUrl(URL.createObjectURL(result.blob), result.width, result.height);
    } catch (e) {
      if (ticket !== seq || !store.getState().open) return;
      store.getState().patch({ previewError: e?.message ?? String(e) });
    } finally {
      if (ticket === seq) store.getState().patch({ previewBusy: false, previewMsg: "" });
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
  function cleanup() {
    seq++;
    if (debounceTimer) clearTimeout(debounceTimer);
    setUrl(null);
    sources = null;
    store.getState().patch({ open: false, photos: [], previewError: null, sourceNote: null, previewBusy: false });
  }
  function close() {
    api2.windows.close(MERGE_WINDOW_ID);
  }
  function openMergeDialog(ids) {
    const photos = ctx.resolvePhotos(ids);
    const err = validateSelection(ctx.readOptions().mode, photos.length);
    if (err) {
      api2.ui.notify({ message: err, tone: "error" });
      return;
    }
    const suggested = suggestMode(photos.map((p) => api2.library.shutterSeconds(p.exif)));
    if (suggested && ctx.readOptions().mode !== suggested) ctx.setOption("mode", suggested);
    store.getState().patch({ open: true, photos, previewError: null, sourceNote: null });
    api2.windows.open(MERGE_WINDOW_ID);
    schedulePreview(true);
  }
  function PreviewOverlay() {
    const { ProgressBar, Text } = api2.ui;
    const t = api2.i18n.useT();
    const busy = store((s) => s.previewBusy);
    const msg = store((s) => s.previewMsg);
    const frac = store((s) => s.previewFrac);
    const error = store((s) => s.previewError);
    if (busy)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: S.overlayBar }, h(ProgressBar, { value: frac })),
        h("div", { style: S.overlayMsg }, h(Text, { role: "status" }, msg || t("Computing preview\u2026")))
      );
    if (error)
      return h(
        "div",
        { style: S.previewOverlay },
        h("div", { style: S.overlayMsg }, h(Text, { tone: "danger", role: "alert", selectable: true }, error))
      );
    return null;
  }
  function PreviewImage() {
    const url = store((s) => s.previewUrl);
    const t = api2.i18n.useT();
    return url ? h("img", { src: url, style: S.previewImg, alt: t("Merge preview"), draggable: false }) : null;
  }
  function MergeWindowContent() {
    const { Button, SegmentedControl, Select, Field, Section, Callout, Stack } = api2.ui;
    const { useState, useEffect } = React2;
    const t = api2.i18n.useT();
    const photos = store((s) => s.photos);
    const sourceNote = store((s) => s.sourceNote);
    const previewError = store((s) => s.previewError);
    const runBusy2 = ctx.isRunBusy();
    const [, setTick] = useState(0);
    useEffect(() => api2.settings.onChange(() => setTick((t2) => t2 + 1)), []);
    useEffect(() => ctx.onRunBusyChange(() => setTick((t2) => t2 + 1)), []);
    useEffect(() => () => {
      if (!api2.windows.isOpen(MERGE_WINDOW_ID)) cleanup();
    }, []);
    const opts = ctx.readOptions();
    const mode = opts.mode;
    const count = photos.length;
    const run2 = t(MODE_TEXT[mode].run);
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
          h(
            Stack,
            { gap: 10 },
            h(Section, { title: t("{count} photos", { count }) }, h(ctx.SelectionStrip, { photos })),
            sourceNote ? h(Callout, { tone: "warning" }, sourceNote) : null,
            h(SegmentedControl, {
              value: mode,
              onChange: (v) => setAndPreview("mode", v),
              options: [
                { value: "focus", label: t("Focus") },
                { value: "hdr", label: "HDR" },
                { value: "pano", label: t("Panorama") }
              ]
            }),
            h(Section, { title: t("Options") }, ...ctx.renderModeOptions(setAndPreview, count, t)),
            h(
              Section,
              { title: t("Output") },
              h(
                Field,
                { label: t("Format") },
                h(Select, {
                  value: opts.output,
                  onChange: (v) => ctx.setOption("output", v),
                  // output format doesn't change the preview
                  options: [
                    { value: "tiff16", label: t("16-bit TIFF (best quality)") },
                    { value: "png", label: t("PNG (8-bit lossless)") },
                    { value: "jpeg", label: t("JPEG (smallest)") }
                  ]
                })
              ),
              h(
                Field,
                { label: t("Working resolution") },
                h(Select, {
                  title: t("The size the full merge runs at \u2014 the preview always runs small and fast."),
                  value: PROCESSING_PRESETS.find((p) => p.longEdge === opts.processingLongEdge)?.value ?? "4000",
                  onChange: (v) => ctx.setOption("processing", v),
                  options: PROCESSING_PRESETS.map((p) => ({ value: p.value, label: t(p.label) }))
                })
              )
            ),
            runBusy2 ? h(Callout, { tone: "info", role: "status" }, t("Another merge is still running \u2014 Merge is available when it finishes.")) : null
          )
        ),
        h(
          "div",
          { style: S.footer },
          h(Button, { full: true, onClick: close }, t("Cancel")),
          h(Button, {
            variant: "primary",
            full: true,
            disabled: runBusy2,
            onClick: merge,
            title: previewError ? t(MODE_TEXT[mode].runAfterFailure) : run2
          }, t("Merge"))
        )
      )
    );
  }
  return {
    MergeWindowContent,
    openMergeDialog,
    disposeMergeDialog: cleanup
  };
}

// src/index.tsx
var ID = "com.safelight.stacking-tools";
var api;
var cat = () => api.stores.useCatalogStore;
var runBusy = false;
var runBusyListeners = /* @__PURE__ */ new Set();
function setRunBusy(busy) {
  runBusy = busy;
  for (const listener of [...runBusyListeners]) listener();
}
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
        onProgress(0.97, say("Encoding output\u2026"));
        assembleStrips(strips, m.width, m.height, m.quarterTurn, opts).then(resolve, reject);
      } else reject(new Error(m.message));
    };
    const onError = (e) => {
      cleanup();
      reject(new Error(e.message || say("The processing worker failed to start.")));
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
      opts,
      messages: templates(api.i18n.t)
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
async function assembleStrips(strips, stitchedWidth, stitchedHeight, quarterTurn, opts) {
  const stitched = new Uint16Array(stitchedWidth * stitchedHeight * 3);
  for (const s of strips) stitched.set(s.data, s.y * stitchedWidth * 3);
  const { data: full, width, height } = quarterTurn ? turnClockwise(stitched, stitchedWidth, stitchedHeight) : { data: stitched, width: stitchedWidth, height: stitchedHeight };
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
  if (runBusy) {
    api.ui.notify({ message: say("Stacking Tools is already working on a merge."), tone: "error" });
    return;
  }
  api.settings.set("mode", mode);
  const c = cat().getState();
  const selected = photos ?? selectionPhotos(c.photos, c.selectedIds);
  const err = validateSelection(mode, selected.length);
  if (err) {
    api.ui.notify({ message: err, tone: "error" });
    return;
  }
  const opts = { ...readOptions(), mode };
  const progress = (frac, msg) => noteProgress(say("{mode} \u2014 {step}", { mode: say(MODE_TEXT[mode].name), step: msg }), frac);
  setRunBusy(true);
  progress(0, say("Preparing\u2026"));
  try {
    progress(5e-3, say("Rendering source photos\u2026"));
    const rendered = await renderSources(
      api.export,
      selected,
      opts.processingLongEdge,
      (p) => progress(5e-3 + 0.015 * (p.total ? p.done / p.total : 0), say("Rendering {done}/{total}", { done: p.done, total: p.total }))
    );
    const { usable, error, note } = summarizeRenders(selected, rendered);
    if (error) throw new Error(error);
    const sourcePhotos = usable.map((r) => r.photo);
    const inputs = stackInputs(usable, (exif) => api.library.shutterSeconds(exif));
    const result = await enqueueMerge(() => {
      recycleWorker();
      return runInWorker(inputs, opts, progress);
    });
    const added = await addStackedPhoto(api, sourcePhotos, result, mode);
    if (!added.ok) throw new Error(added.reason ?? say("Failed to save the result."));
    if (added.id) {
      cat().getState().select(added.id);
      cat().getState().setActivePhoto(added.id);
    }
    const saved = say(MODE_TEXT[mode].saved, { filename: added.filename ?? "" });
    if (note) noteResult(`${saved} ${note}`, "warning");
    else noteResult(saved, "success");
  } catch (e) {
    const msg = e?.message ?? String(e);
    noteResult(say(MODE_TEXT[mode].failed, { reason: msg }), "error");
    recycleWorker();
  } finally {
    setRunBusy(false);
  }
}
var S2 = {
  strip: { display: "flex", gap: "4px", flexWrap: "wrap" },
  thumb: { width: "44px", height: "44px", borderRadius: "3px", overflow: "hidden", background: "var(--color-surface-3)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 },
  thumbImg: { width: "100%", height: "100%", objectFit: "cover", display: "block" },
  thumbMore: { width: "44px", height: "44px", borderRadius: "3px", background: "var(--color-surface-2)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }
};
var STRIP_MAX = 12;
function selectionPhotos(photos, selectedIds) {
  return photos.filter((p) => selectedIds.has(p.id)).sort((a, b) => a.filename.localeCompare(b.filename, void 0, { numeric: true, sensitivity: "base" }));
}
function SelectionStrip({ photos }) {
  const t = api.i18n.useT();
  const shown = photos.slice(0, STRIP_MAX);
  const extra = photos.length - shown.length;
  return h(
    "div",
    { style: S2.strip, title: t("Merged in filename order") },
    ...shown.map(
      (p) => h(
        "div",
        { key: p.id, style: S2.thumb, title: p.filename },
        p.thumbnailUrl ? h("img", { src: p.thumbnailUrl, style: S2.thumbImg, draggable: false, alt: p.filename }) : null
      )
    ),
    extra > 0 ? h("div", { style: S2.thumbMore, title: t("{count} more", { count: extra }) }, h(api.ui.Badge, null, `+${extra}`)) : null
  );
}
var DEGHOST_TIP = "Where subjects moved between frames, use the reference exposure instead \u2014 stops ghosting in handheld brackets";
var FEATURE_DENSITY_OPTIONS = [
  { value: "normal", label: "Normal (fast)" },
  { value: "high", label: "High (low-texture scenes)" },
  { value: "veryhigh", label: "Very high (difficult scenes, slow)" }
];
function modeOptionFields(set, selCount, t) {
  const { SegmentedControl, Select, Toggle, Field } = api.ui;
  const field = (key, label, control, title) => h(Field, { key, label: t(label), title: title === void 0 ? void 0 : t(title) }, control);
  const opts = readOptions();
  const mode = opts.mode;
  if (mode === "focus")
    return [
      field(
        "fa",
        "Auto-align frames",
        h(Toggle, { checked: opts.focusAlign, onChange: (v) => set("focusAlign", v) }),
        "Register each slice to its neighbour (shift, rotation, focus-breathing scale) and match its brightness to the reference frame."
      ),
      field(
        "fm",
        "Method",
        h(SegmentedControl, {
          value: opts.focusMethod,
          size: "sm",
          onChange: (v) => set("focusMethod", v),
          options: [
            { value: "detail", label: t("Detail"), title: t("Max-contrast pyramid fusion \u2014 sharpest, most detail") },
            { value: "smooth", label: t("Smooth"), title: t("Contrast-weighted average \u2014 calmer on noise") }
          ]
        })
      )
    ];
  if (mode === "hdr")
    return [
      field(
        "ha",
        "Auto-align frames",
        h(Toggle, { checked: opts.hdrAlign, onChange: (v) => set("hdrAlign", v) }),
        "Align handheld brackets across exposures."
      ),
      field(
        "hd",
        "Deghost",
        h(SegmentedControl, {
          value: opts.hdrDeghost,
          size: "sm",
          onChange: (v) => set("hdrDeghost", v),
          options: [
            { value: "off", label: t("Off"), title: t("No deghosting") },
            { value: "low", label: t("Low"), title: t(DEGHOST_TIP) },
            { value: "medium", label: t("Med"), title: t(DEGHOST_TIP) },
            { value: "high", label: t("High"), title: t(DEGHOST_TIP) }
          ]
        })
      ),
      field(
        "hm",
        "Method",
        h(SegmentedControl, {
          value: opts.hdrMethod,
          size: "sm",
          onChange: (v) => set("hdrMethod", v),
          options: [
            { value: "fusion", label: t("Exposure fusion"), title: t("Mertens fusion \u2014 ready to use, no tone mapping (recommended)") },
            {
              value: "radiance",
              label: t("Radiance"),
              title: t("Debevec radiance map + tone mapping \u2014 needs a bracket of EXIF shutter speeds; equal speeds fuse instead")
            }
          ]
        })
      ),
      opts.hdrMethod === "radiance" ? field(
        "ht",
        "Tone mapping",
        h(Select, {
          value: opts.hdrTonemap,
          onChange: (v) => set("hdrTonemap", v),
          options: [
            { value: "reinhard", label: t("Photographic (natural)") },
            { value: "drago", label: t("Drago (logarithmic)") },
            { value: "mantiuk", label: t("Mantiuk (contrast)") }
          ]
        })
      ) : null
    ];
  const planarActive = opts.panoProjection === "planar" || opts.panoProjection === "auto" && selCount > 0 && selCount < 3;
  return [
    field(
      "pp",
      "Projection",
      h(Select, {
        title: t("Cylindrical for a swept row of shots; planar keeps straight lines straight for 2-frame architectural pairs."),
        value: opts.panoProjection,
        onChange: (v) => set("panoProjection", v),
        options: [
          { value: "auto", label: t("Auto (cylindrical for 3+ frames)") },
          { value: "cylindrical", label: t("Cylindrical") },
          { value: "planar", label: t("Planar") }
        ]
      })
    ),
    field(
      "ps",
      "Straighten horizon",
      h(Toggle, { checked: opts.panoStraighten, onChange: (v) => set("panoStraighten", v) }),
      "Level the camera track (wave correction)."
    ),
    field(
      "psm",
      "Deghost",
      h(Toggle, { checked: opts.panoSeams, onChange: (v) => set("panoSeams", v) }),
      "Give every pixel to a single frame, cut where neighbours agree best \u2014 removes the ghosting a cross-fade leaves in overlaps (parallax, moving subjects), but can reveal small brightness differences along the cuts."
    ),
    planarActive ? field(
      "pb",
      "Blend",
      h(SegmentedControl, {
        value: opts.panoBlend,
        size: "sm",
        onChange: (v) => set("panoBlend", v),
        options: [
          { value: "multiband", label: t("Multi-band"), title: t("Seamless multi-resolution blend (recommended)") },
          { value: "feather", label: t("Feather"), title: t("Faster distance-weighted blend") }
        ]
      })
    ) : null,
    field(
      "pf",
      "Feature matching",
      h(Select, {
        title: t("How many alignment features to detect. Raise it for low-texture scenes that fail to match."),
        value: opts.featureDensity,
        onChange: (v) => set("featureDensity", v),
        options: FEATURE_DENSITY_OPTIONS.map((o) => ({ ...o, label: t(o.label) }))
      })
    )
  ];
}
function activate(_api) {
  api = _api;
  setReact(api.react);
  setTranslation(api.i18n.t);
  mergeDialog = createMergeDialog({
    api,
    react: api.react,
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
    isRunBusy: () => runBusy,
    onRunBusyChange: (listener) => {
      runBusyListeners.add(listener);
      return () => void runBusyListeners.delete(listener);
    },
    SelectionStrip,
    renderModeOptions: modeOptionFields
  });
  api.registerWindow({
    id: MERGE_WINDOW_ID,
    title: "Merge preview",
    component: mergeDialog.MergeWindowContent,
    maximizable: true
  });
  api.registerGridMenuItem({
    id: `${ID}.merge`,
    label: (ids) => api.i18n.t("Merge {count} photos\u2026", { count: ids.length }),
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
        label: "Panorama: feature matching",
        type: "select",
        default: DEFAULT_OPTIONS.featureDensity,
        hint: "How many alignment features to detect. Raise it for low-texture scenes that fail to match.",
        options: FEATURE_DENSITY_OPTIONS
      }
    ]
  });
}
function deactivate() {
  runNotice = null;
  setTranslation(null);
  mergeDialog?.disposeMergeDialog();
  mergeDialog = null;
  runBusyListeners.clear();
  worker?.terminate();
  worker = null;
}
export {
  activate,
  deactivate
};
