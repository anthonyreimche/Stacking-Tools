import test from "node:test";
import assert from "node:assert/strict";
import {
  stripExt,
  naturalSort,
  outputBaseName,
  uniqueFilename,
} from "./naming.ts";

test("stripExt", () => {
  assert.equal(stripExt("IMG_001.NEF"), "IMG_001");
  assert.equal(stripExt("a.b.c.jpg"), "a.b.c");
  assert.equal(stripExt("noext"), "noext");
  assert.equal(stripExt(".hidden"), ".hidden");
});

test("naturalSort orders numerically", () => {
  assert.deepEqual(
    naturalSort(["IMG_10.jpg", "IMG_2.jpg", "IMG_1.jpg"]),
    ["IMG_1.jpg", "IMG_2.jpg", "IMG_10.jpg"],
  );
});

test("outputBaseName spans first..last in natural order", () => {
  assert.equal(
    outputBaseName(["IMG_9.jpg", "IMG_11.jpg", "IMG_10.jpg"], "focus"),
    "IMG_9-IMG_11_focus",
  );
  assert.equal(outputBaseName(["a.tif"], "hdr"), "a_hdr");
  assert.equal(outputBaseName(["x.jpg", "y.jpg"], "pano"), "x-y_pano");
});

test("uniqueFilename avoids case-insensitive collisions", () => {
  const taken = new Set(["shot_focus.tif", "SHOT_FOCUS_2.tif"]);
  assert.equal(uniqueFilename("shot_focus", "tif", taken), "shot_focus_3.tif");
  assert.equal(uniqueFilename("fresh", "tif", taken), "fresh.tif");
});
