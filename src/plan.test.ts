import test from "node:test";
import assert from "node:assert/strict";
import {
  validateSelection,
  summarizeRenders,
  MIN_FRAMES,
  longEdgeForPreset,
  suggestMode,
  DEFAULT_OPTIONS,
  PROCESSING_PRESETS,
  sourceRenderSettings,
  renderSources,
} from "./plan.ts";
import { shutterToSeconds } from "./util.ts";

test("validateSelection needs 2+ photos", () => {
  assert.match(validateSelection("focus", 1) ?? "", /at least 2/);
  assert.match(validateSelection("hdr", 0) ?? "", /at least 2/);
  assert.equal(validateSelection("pano", 2), null);
  assert.equal(validateSelection("focus", 12), null);
});

const sel = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `p${i}`, filename: `IMG_${i + 1}.jpg` }));
const render = (id: string, ok = true) => ({ photo: { id }, blob: ok ? new Blob(["x"]) : null });

test("summarizeRenders keeps every frame and says nothing when all render", () => {
  const selected = sel(5);
  const s = summarizeRenders(selected, selected.map((p) => render(p.id)));
  assert.equal(s.usable.length, 5);
  assert.deepEqual(s.skipped, []);
  assert.equal(s.error, null);
  assert.equal(s.note, null);
});

test("summarizeRenders names a frame whose render failed instead of dropping it silently", () => {
  const selected = sel(5);
  const rendered = selected.map((p) => render(p.id, p.id !== "p2"));
  const s = summarizeRenders(selected, rendered);
  assert.equal(s.usable.length, 4);
  assert.deepEqual(s.skipped, ["IMG_3.jpg"]);
  assert.equal(s.error, null);
  assert.match(s.note ?? "", /4 of 5/);
  assert.match(s.note ?? "", /IMG_3\.jpg/);
});

test("summarizeRenders counts a photo the render never returned as skipped", () => {
  const selected = sel(3);
  const s = summarizeRenders(selected, [render("p0"), render("p1")]);
  assert.deepEqual(s.skipped, ["IMG_3.jpg"]);
  assert.equal(s.usable.length, 2);
});

test("summarizeRenders refuses to merge when fewer than the minimum remain", () => {
  const selected = sel(4);
  const s = summarizeRenders(selected, [render("p0"), render("p1", false), render("p2", false), render("p3", false)]);
  assert.equal(s.usable.length, 1);
  assert.match(s.error ?? "", /1 of 4/);
  assert.match(s.error ?? "", /IMG_2\.jpg/);
  assert.match(s.error ?? "", new RegExp(`at least ${MIN_FRAMES}`));
});

test("summarizeRenders shortens a long list of skipped frames", () => {
  const selected = sel(10);
  const s = summarizeRenders(selected, selected.map((p, i) => render(p.id, i >= 5)));
  assert.equal(s.skipped.length, 5);
  assert.match(s.note ?? "", /IMG_1\.jpg, IMG_2\.jpg, IMG_3\.jpg and 2 more/);
});

test("longEdgeForPreset maps presets, defaults to full (0)", () => {
  assert.equal(longEdgeForPreset("full"), 0);
  assert.equal(longEdgeForPreset("4000"), 4000);
  assert.equal(longEdgeForPreset("bogus"), 0);
  // Every preset resolves.
  for (const p of PROCESSING_PRESETS)
    assert.equal(longEdgeForPreset(p.value), p.longEdge);
});

test("defaults are sane", () => {
  assert.equal(DEFAULT_OPTIONS.output, "tiff16");
  assert.equal(DEFAULT_OPTIONS.processingLongEdge, 4000); // full res OOMs the wasm heap on modern sensors
  assert.equal(DEFAULT_OPTIONS.hdrMethod, "fusion");
  assert.equal(DEFAULT_OPTIONS.hdrDeghost, "off"); // replacement costs SNR — opt-in, like Lightroom
  assert.equal(DEFAULT_OPTIONS.focusMethod, "detail");
});

test("suggestMode reads a shutter-speed spread as an exposure bracket", () => {
  // A ±2 EV bracket → HDR.
  assert.equal(suggestMode(["1/1000", "1/250", "1/60"]), "hdr");
  // Identical exposures could be a focus ramp or a panorama — no call to make.
  assert.equal(suggestMode(["1/250", "1/250", "1/250"]), null);
  // Sub-half-stop drift (auto-exposure wobble on a pano sweep) is not a bracket.
  assert.equal(suggestMode(["1/250", "1/280"]), null);
  // Missing EXIF stays neutral.
  assert.equal(suggestMode([undefined, undefined]), null);
  assert.equal(suggestMode(["1/250"]), null);
});

test("preflightMemory passes reasonable runs and rejects doomed ones", async () => {
  const { preflightMemory, WASM_BUDGET_BYTES } = await import("./plan.ts");
  const frame33mp = { width: 7008, height: 4672 }; // Sony A7 V-class sensor

  // Calibration: 16-bit frames through the real wasm build (1 GB heap), the
  // largest working size each mode completes at. Focus fits to ~11.7 MP at
  // any depth, a 3-frame HDR bracket to ~11.3 MP and a 5-frame one to
  // ~10.2 MP; the preflight passes runs up to ~95% of those.

  // 10-frame focus stack at the 4000px default (10.7 MP): fine (lazy decode,
  // one pyramid in flight, nothing held per frame).
  const okFocus = preflightMemory("focus", Array(10).fill(frame33mp), 4000);
  assert.equal(okFocus.ok, true);
  assert.ok(okFocus.estimatedBytes < WASM_BUDGET_BYTES);

  // The same stack at FULL resolution: over budget, with an actionable message.
  const badFocus = preflightMemory("focus", Array(10).fill(frame33mp), 0);
  assert.equal(badFocus.ok, false);
  assert.match(badFocus.reason ?? "", /Working resolution/);

  // A 4:3 sensor at 4000px works at 12 MP, past the measured focus ceiling.
  const frame48mp43 = { width: 8000, height: 6000 };
  const tallFocus = preflightMemory("focus", Array(5).fill(frame48mp43), 4000);
  assert.equal(tallFocus.ok, false);
  assert.match(tallFocus.reason ?? "", /3000 px/);

  // HDR holds every 16-bit frame while the exposure fusion folds one frame's
  // float pyramid at a time: a 3-frame bracket runs at the 4000px default, a
  // 5-frame one needs 3000px.
  assert.equal(preflightMemory("hdr", Array(5).fill(frame33mp), 0).ok, false);
  assert.equal(preflightMemory("hdr", Array(3).fill(frame33mp), 4000).ok, true);
  const hdr5at4000 = preflightMemory("hdr", Array(5).fill(frame33mp), 4000);
  assert.equal(hdr5at4000.ok, false);
  assert.match(hdr5at4000.reason ?? "", /3000 px/);
  assert.equal(preflightMemory("hdr", Array(5).fill(frame33mp), 3000).ok, true);

  // Planar panorama (2 frames = auto→planar): whole-canvas blend of 16-bit
  // frames; either blend needs 2000px for a pair of 33 MP sources.
  assert.equal(preflightMemory("pano", Array(2).fill(frame33mp), 4000, "multiband").ok, false);
  assert.equal(preflightMemory("pano", Array(2).fill(frame33mp), 4000, "feather").ok, false);
  assert.equal(preflightMemory("pano", Array(2).fill(frame33mp), 3000, "multiband").ok, false);
  assert.equal(preflightMemory("pano", Array(2).fill(frame33mp), 2000, "multiband").ok, true);
  assert.equal(preflightMemory("pano", Array(2).fill(frame33mp), 2000, "feather").ok, true);

  // Cylindrical panorama (3+ frames) blends in strips — a 12-frame full-res row
  // passes where the planar model would be hopeless.
  assert.equal(preflightMemory("pano", Array(12).fill(frame33mp), 0, "multiband").ok, true);
  assert.equal(preflightMemory("pano", Array(12).fill(frame33mp), 4000, "multiband").ok, true);
  // Forcing planar on that row still gets the whole-canvas rejection.
  assert.equal(
    preflightMemory("pano", Array(12).fill(frame33mp), 4000, "multiband", "planar").ok,
    false,
  );

  // Unknown dimensions still produce a finite estimate (24MP fallback).
  const unknown = preflightMemory("focus", [{ width: 0, height: 0 }, { width: 0, height: 0 }], 4000);
  assert.equal(unknown.ok, true);
  assert.ok(unknown.estimatedBytes > 0);
});

test("sources render as 16-bit sRGB PNGs at the working long edge, unsharpened", () => {
  // The merges read sources as sRGB-encoded, unsharpened pixels and write an
  // untagged result, so the user's export colour space, output sharpening and
  // metadata choices must not reach them.
  const neutral = { colorSpace: "srgb", sharpenAmount: 0, includeMetadata: false, includeLocation: false };
  assert.deepEqual(sourceRenderSettings(4000), { format: "image/png", pngBitDepth: 16, longEdge: 4000, ...neutral });
  // Full resolution asks for the original size.
  assert.deepEqual(sourceRenderSettings(0), { format: "image/png", pngBitDepth: 16, longEdge: null, ...neutral });
});

test("sources render without the user's export processors, so a watermark isn't stacked into every frame", async () => {
  const calls: { settings: unknown; options: unknown }[] = [];
  const exportApi = {
    renderPhotos: async (_photos: unknown[], settings?: unknown, _progress?: unknown, options?: unknown) => {
      calls.push({ settings, options });
      return [];
    },
  };
  await renderSources(exportApi, [], 4000, () => {});
  assert.deepEqual(calls, [{ settings: sourceRenderSettings(4000), options: { processors: false } }]);
});

test("shutterToSeconds parses EXIF exposure strings", () => {
  assert.equal(shutterToSeconds("1/250"), 1 / 250);
  assert.equal(shutterToSeconds("0.5"), 0.5);
  assert.equal(shutterToSeconds("2"), 2);
  assert.equal(shutterToSeconds("1/1.6"), 1 / 1.6);
  assert.equal(shutterToSeconds("1/250 s"), 1 / 250);
  assert.equal(shutterToSeconds(undefined), null);
  assert.equal(shutterToSeconds("bogus"), null);
});
