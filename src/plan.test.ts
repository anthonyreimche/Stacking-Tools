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
  stackInputs,
} from "./plan.ts";
import { exposureFromExif } from "./util.ts";
import { shutterSeconds } from "./test-support/shutter-seconds.ts";

test("validateSelection needs 2+ photos", () => {
  assert.match(validateSelection("focus", 1) ?? "", /at least 2/);
  assert.match(validateSelection("hdr", 0) ?? "", /at least 2/);
  assert.equal(validateSelection("pano", 2), null);
  assert.equal(validateSelection("focus", 12), null);
});

test("validateSelection names each mode as it reads mid-sentence", () => {
  assert.equal(validateSelection("focus", 1), "Select at least 2 photos for the focus stack.");
  assert.equal(validateSelection("hdr", 1), "Select at least 2 photos for the HDR merge.");
  assert.equal(validateSelection("pano", 1), "Select at least 2 photos for the panorama.");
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

test("summarizeRenders says why a frame didn't render, once for frames that share the reason", () => {
  const selected = sel(5);
  const why = "There isn't enough memory.";
  const rendered = selected.map((p, i) => (i < 2 ? { ...render(p.id, false), failure: why } : render(p.id)));
  assert.equal(summarizeRenders(selected, rendered).note, `Using 3 of 5 photos; could not render IMG_1.jpg, IMG_2.jpg. ${why}`);

  const s = summarizeRenders(sel(2), rendered.slice(0, 2));
  assert.match(s.error ?? "", /needs at least 2\. Skipped: IMG_1\.jpg, IMG_2\.jpg\. There isn't enough memory\.$/);
});

test("summarizeRenders names the frames that weren't made from the whole photo", () => {
  const selected = sel(5);
  const used = ["preview", "decoder", "smaller", "incomplete", undefined];
  const s = summarizeRenders(selected, selected.map((p, i) => ({ ...render(p.id), standIn: used[i] })));
  assert.equal(s.usable.length, 5);
  assert.equal(
    s.note,
    [
      "Used the camera's preview, as Safelight can't open the RAW yet: IMG_1.jpg.",
      "Used a backup decoder, as the usual one failed, so colours and detail may differ: IMG_2.jpg.",
      "Used a smaller version, as the whole photo is too large for this computer: IMG_3.jpg.",
      "Used what could be read, as the file is cut short on disk: IMG_4.jpg.",
    ].join(" "),
  );
});

test("summarizeRenders says both when a frame is missing and another is a stand-in", () => {
  const selected = sel(3);
  const s = summarizeRenders(selected, [render("p0"), { ...render("p1"), standIn: "preview" }, render("p2", false)]);
  assert.match(s.note ?? "", /could not render IMG_3\.jpg\. Used the camera's preview.*: IMG_2\.jpg\.$/);
});

test("summarizeRenders still names a frame made in a way it has no words for", () => {
  const selected = sel(2);
  const s = summarizeRenders(selected, [render("p0"), { ...render("p1"), standIn: "something-new" }]);
  assert.equal(s.note, "Not made from the whole photo: IMG_2.jpg.");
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
  assert.equal(suggestMode([1 / 1000, 1 / 250, 1 / 60]), "hdr");
  // Identical exposures could be a focus ramp or a panorama — no call to make.
  assert.equal(suggestMode([1 / 250, 1 / 250, 1 / 250]), null);
  // Sub-half-stop drift (auto-exposure wobble on a pano sweep) is not a bracket.
  assert.equal(suggestMode([1 / 250, 1 / 280]), null);
  // Missing EXIF stays neutral.
  assert.equal(suggestMode([null, null]), null);
  assert.equal(suggestMode([1 / 250, null]), null);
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
  assert.match(hdr5at4000.reason ?? "", /^This HDR merge needs ~\d+ MB/);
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

test("exposureFromExif is t·ISO/100/N², null when EXIF is incomplete", () => {
  assert.equal(exposureFromExif(1 / 250, 4, 400), (1 / 250) * 4 / 16);
  assert.equal(exposureFromExif(2, 1, 100), 2);
  assert.equal(exposureFromExif(null, 4, 400), null);
  assert.equal(exposureFromExif(1 / 250, undefined, 400), null);
  assert.equal(exposureFromExif(1 / 250, 4, 0), null);
});

test("stackInputs takes each frame's shutter seconds from Safelight's reading", () => {
  const photo = (id: string, exif: Record<string, unknown>) =>
    ({ id, filename: `${id}.ARW`, width: 6000, height: 4000, exif }) as never;
  const blob = new Blob(["x"]);
  const asked: unknown[] = [];
  const inputs = stackInputs(
    [
      { photo: photo("a", { shutterSpeed: "1/250", aperture: 8, iso: 100, focalLength35mm: 24 }), blob, width: 1600, height: 1067 },
      { photo: photo("b", {}), blob, width: 0, height: 0 },
    ],
    (exif) => {
      asked.push(exif.shutterSpeed);
      return shutterSeconds(exif);
    },
  );
  assert.deepEqual(asked, ["1/250", undefined]);
  assert.deepEqual(inputs, [
    { blob, filename: "a.ARW", shutterSeconds: 1 / 250, aperture: 8, iso: 100, focal35: 24, width: 1600, height: 1067 },
    { blob, filename: "b.ARW", shutterSeconds: undefined, aperture: undefined, iso: undefined, focal35: undefined, width: 6000, height: 4000 },
  ]);
});
