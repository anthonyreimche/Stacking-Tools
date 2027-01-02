# Stacking Tools

Focus stacking, HDR exposure merge and panorama stitching for
[SafeLight](https://github.com/anthonyreimche/safelight). Select two or more
photos, pick a mode, and get one combined image written back to your library as a
16-bit TIFF (or PNG / JPEG). Everything runs on your machine — a bundled build of
OpenCV does the alignment and blending; nothing is uploaded.

![Five tall photos of a city at night are picked, Merge and Panorama are chosen, and the preview shows them as one wide picture.](media/clip-panorama.webp)

## What it does

- **Focus stacking** — combine frames focused at different distances into one
  all-in-focus image. Great for macro and product work where no single frame holds
  the whole subject sharp.
- **HDR merge** — blend an exposure bracket into a single image that keeps detail in
  both the shadows and the highlights.
- **Panorama stitching** — align and blend overlapping frames into a wide panorama.

## How it works

Each mode is built from proven image-processing methods rather than a naive average:

- **Alignment.** Focus slices are registered with a dense, coarse-to-fine
  **ECC affine** fit (shift, rotation and focus-breathing scale) — keypoints
  vanish on defocused frames, intensity registration doesn't — and each
  slice's brightness is matched to the reference so an aperture-priority
  drift can't blotch the fuse. HDR frames use ORB feature matching and a
  RANSAC homography on histogram-equalized greys so features match across
  exposures; panoramas match on local-contrast-normalized greys so an
  auto-exposure sweep keeps its feature supply. Every mode matches
  **adjacent frames** — the neighbouring focus slice or the next exposure step,
  where content actually corresponds — and composes the pairwise transforms out
  to the middle reference, instead of forcing a blurry or 3-stops-away frame to
  match the middle directly. Brackets are put in **exposure order** first
  (from EXIF, else from brightness), so a camera's 0 / − / + file order merges
  exactly like − / 0 / +.
- **Deghosting (HDR).** Anything that moved between exposures would ghost through
  the fusion. With Deghost on (Low / Med / High), each frame is compared
  against the reference at matched brightness — a per-value **histogram LUT**,
  so the match holds across the whole tonal range even though renders carry a
  tone curve — and moving content is replaced with the reference's, so people
  and foliage stay solid. Clipped highlights and shadows are excluded so they
  never count as motion.
- **Focus fusion.** *Detail* mode does Laplacian-pyramid **max-contrast selection**
  (the classic Burt–Adelson multiresolution fuse): at every scale and pixel it keeps
  the sharpest frame's detail, then reconstructs — seam-free, maximum sharpness.
  *Smooth* mode does a contrast-weighted average, which is calmer on noise. Both
  know where each aligned slice actually has content, so a frame's edges never
  darken or smear the result.
- **HDR.** *Exposure fusion* (Mertens, with contrast, saturation *and*
  well-exposedness weighting) blends the well-exposed parts of each frame
  through a weighted Laplacian pyramid — no tone mapping, ready to use, and the
  recommended default. *Radiance* mode recovers a true HDR radiance map (Debevec,
  with a single neutral response recovered robustly from the bracket) from the
  frames' EXIF shutter speeds, keeps highlights blown in every frame white, and
  tone-maps it with a photographic operator that preserves colour.
- **Panorama.** Rows of 3+ frames stitch on a **cylindrical projection** through
  a full **rotation model**: every frame's camera rotation, the shared focal
  length (seeded from EXIF or auto-calibrated) and the lens's **radial
  distortion** are refined together by **bundle adjustment** over the pairwise
  feature matches — the same optimization commercial stitchers run, so handheld
  pitch, roll, drift and barrel distortion can't split the sky from the ground,
  and no separate lens-correction step is needed. Soft priors keep the EXIF
  focal and a small distortion in charge when the matches sit only on the
  ground (a landscape with a featureless sky), where the data alone can't tell
  a focal error from an r⁴ distortion term. **Wave correction** levels the
  horizon. Exposure is equalized by a **photometric model fitted to the
  overlaps**: **global exposure compensation** seeds it (measured from each
  overlap, with the frames' EXIF exposure as fallback, so an auto-exposure
  sweep of several stops merges seamlessly), then each frame gets a smooth
  **luma response curve** (tone-curved renders diverge per value, not by a
  constant), the whole row shares one **lens-falloff curve** fitted in source
  coordinates (vignetting is corrected where it happens, so uncorrected lenses
  stop banding at every overlap), and per-frame **channel gains** absorb white-
  balance drift within tight bounds. Luma-driven and parametric, the model
  can't invent colour casts or local structure. With **Deghost** on (the default), a
  **graph-cut seam finder** assigns every pixel one source frame — the cut is
  free-form (min-cut, not a vertical path), routes around anything that moved
  or misaligns, merges the two positions of a moved subject so only one copy
  survives, and prefers hiding in texture over crossing smooth sky. The blend
  is **hybrid**: fine detail stays single-source (nothing can double) while
  the coarse tone cross-fades through widened ownership (nothing can band).
  Off, a plain multi-band cross-fade is used. The mosaic is **auto-cropped** to its
  fully-covered core, so no empty corners remain. 2-frame pairs default to
  planar projection, which keeps straight lines straight for architectural
  work. Blending is a normalized multi-band blend, processed in
  **memory-bounded strips**, so a panorama's size is limited by your disk, not
  by the processing heap.

The source photos are rendered as 16-bit sRGB PNGs at the working resolution,
without output sharpening whatever the export preferences say, and the
merge runs on those 16 bits in floating point, so the default 16-bit TIFF output
carries the sources' full precision as well as what the blend adds: heavy tonal
blends don't band and the result is a solid master for further editing in
Develop. Steps that only see an 8-bit copy (feature matching, the seam and
exposure fits, ghost detection, HDR radiance calibration) steer the merge; their
transforms, masks and curves are applied to the 16-bit pixels. On a device that
can't render 16-bit, or Safelight before 3.1.0, the sources arrive at 8 bits.
All processing happens in a dedicated background worker thread, so the app
stays responsive during a long merge.

## Using it

The workflow is preview-first:

1. In the **Library**, select the photos to combine (two or more), then
   right-click ▸ **Merge N photos…** (or press `Ctrl+Shift+K`).
2. The **merge preview** opens: a fast reduced-resolution merge of exactly those
   frames, with the mode (Focus / HDR / Panorama — preselected from EXIF when the
   shutter speeds read as a bracket) and every option beside it, including the
   output format and working resolution. Change an option and the preview
   recomputes in seconds.
3. Press **Merge**. The full-resolution merge runs in the background (progress in
   a notice at the bottom of the window); the combined image is written next to the source photos and
   added to your library, selected and ready to develop.

Tips:

- Shoot focus and HDR sets on a tripod when you can; the auto-align handles handheld
  sets but a stable base is always cleaner.
- For panoramas, overlap each frame by roughly 30%; frames are stitched in filename
  order regardless of selection order.
- **Working resolution** (Output section) is the size the merge runs at — 4000 px by
  default. Full resolution is available, but the engine has a fixed memory ceiling; a
  run that can't fit is refused up front with a suggested setting rather than failing
  minutes in.
- When a frame can't be rendered, or isn't made from the whole photo (the camera's
  preview of a RAW Safelight can't open yet, say), the merge window and the notice at
  the end name it and say why.

## Options

| Mode | Option | Notes |
| --- | --- | --- |
| Focus | Auto-align | Dense ECC registration of each slice to its neighbour (shift, rotation, focus-breathing scale) plus brightness matching. |
| Focus | Method | *Detail* (pyramid max-contrast) or *Smooth* (weighted average). |
| HDR | Auto-align | Registers handheld brackets across exposures. |
| HDR | Deghost | Off / Low / Med / High — replaces subject motion with reference content so it can't ghost. |
| HDR | Method | *Exposure fusion* (Mertens) or *Radiance* (Debevec + tonemap). |
| HDR | Tone mapping | Photographic / Drago / Mantiuk, for Radiance mode. |
| Panorama | Projection | *Auto* (cylindrical for 3+ frames), *Cylindrical*, or *Planar*. |
| Panorama | Straighten horizon | Removes the vertical drift of a handheld sweep. |
| Panorama | Deghost | Default on. Free-form graph-cut seams give fine detail a single source (one copy of anything that moved) while coarse tone blends wide — deghosted without banding, both projections. |
| Panorama | Blend (planar) | *Multi-band* (seamless) or *Feather* (fast). |
| Panorama | Feature matching | Normal / High / Very high — raise for low-texture scenes. HDR alignment uses a fixed feature count. |
| All | Output format | 16-bit TIFF, PNG, or JPEG. Very large panoramas save as TIFF. |
| All | Working resolution | The size merges run at. Focus/HDR are bounded per frame; panoramas blend in strips and can grow far larger. |

## Languages

From 2.8.0, on Safelight 3.2.11 or newer, the merge window, its notices and
progress, the merge's error messages, the grid menu item, the shortcut and
Preferences ▸ Stacking Tools follow Safelight's language: English, French,
German, Simplified Chinese and Traditional Chinese. The translations are in
`locales/`, keyed by the English text; `locales/en.json` holds only the
English plural forms. Each run hands the worker its messages in the language
in use. Low-level decoder and OpenCV failures stay in English.

## Install

**From the Extensions store** (recommended): search for *Stacking Tools* in
SafeLight ▸ Extensions and install.

**From source:**

```sh
npm install
npm run build          # bundles dist/index.js and vendors dist/vendor/opencv.js
npm run install-local  # copies the built extension into SafeLight's plugins folder
```

Then restart SafeLight (or re-enable the extension).

Needs Safelight 3.2.9 (`api.library.shutterSeconds`, which reads each frame's shutter speed for radiance HDR, panorama exposure matching and the HDR suggestion).

## Notes & limits

- Panorama assumes a single row of frames with normal overlap, panned side to side
  or tilted up and down (floor to ceiling); extreme wide-angle or multi-row grids
  may not stitch cleanly.
- Frames shot on auto ISO or auto exposure are matched to one another, and the
  whole panorama is set where no frame's highlights are pushed past white: a dark
  part of the scene stays darker, with the 16-bit result's room to lift it.
- Shoot panoramas without a polarizer and with the same develop settings on every
  frame: exposure, response and lens falloff are equalized automatically, but a
  polarizer's brightness gradient changes with the pan direction and no
  photometric model can undo it.
- Radiance HDR needs valid EXIF shutter speeds that differ across the frames;
  without them it falls back to exposure fusion automatically.
- Frames that can't be auto-aligned are used as shot (you'll see a note), rather than
  failing the whole run.

## Development

```sh
npm test        # unit tests + real-OpenCV algorithm tests (pyramid, homography, ECC,
                # focus/HDR fusion, panorama) run in Node
npm run typecheck
```

## Credits & licence

Stacking Tools is MIT-licensed (see [LICENSE](LICENSE)). It bundles
[OpenCV](https://opencv.org/) via
[`@techstark/opencv-js`](https://github.com/TechStark/opencv-js) (Apache-2.0) for the
alignment and blending primitives; its licence is in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md), which ships with every release.
