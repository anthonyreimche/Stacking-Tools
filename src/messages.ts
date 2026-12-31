// The extension's messages outside its React components: progress steps,
// notices and the errors a merge explains. They are keyed by their English
// text, as the locale files are. On the main thread Safelight's api.i18n
// translates them; the OpenCV worker has no api, so each run brings the
// templates the main thread translated (`templates`), and `say` fills them in
// there. Until either is set, as in the unit tests, a message reads as its
// English, filled in.

import type { StackMode } from "./naming.ts";

export type MessageValues = Readonly<Record<string, string | number>>;
export type Translate = (key: string, values?: MessageValues) => string;

const fill = (text: string, values?: MessageValues): string =>
  text.replace(/\{(\w+)\}/g, (token, name: string) => (values?.[name] === undefined ? token : String(values[name])));

const english: Translate = (key, values) => fill(key, values);

let translate: Translate = english;

/** `key` in the language in use, its `{placeholders}` filled from `values`. */
export function say(key: string, values?: MessageValues): string {
  return translate(key, values);
}

/** Translate through `t` (api.i18n.t on the main thread); null goes back to English. */
export function setTranslation(t: Translate | null): void {
  translate = t ?? english;
}

/** Translate from templates a run brought to the worker. */
export function setTemplates(table: Readonly<Record<string, string>>): void {
  translate = (key, values) => fill(table[key] ?? key, values);
}

/** Each mode's sentences whole: in other languages a mode's name changes the
 *  words around it. */
export const MODE_TEXT: Record<StackMode, Readonly<Record<"name" | "tooFew" | "saved" | "failed" | "tooBig" | "tooBigAtAny" | "run" | "runAfterFailure", string>>> = {
  focus: {
    name: "Focus stack",
    tooFew: "Select at least {count} photos for the focus stack.",
    saved: "Focus stack saved as {filename}.",
    failed: "Focus stack failed: {reason}",
    tooBig: "This focus stack needs ~{size} MB of processing memory — beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This focus stack needs ~{size} MB of processing memory — beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution focus stack",
    runAfterFailure: "Run the full-resolution focus stack — it uses more resolution and can succeed where the preview failed",
  },
  hdr: {
    name: "HDR merge",
    tooFew: "Select at least {count} photos for the HDR merge.",
    saved: "HDR merge saved as {filename}.",
    failed: "HDR merge failed: {reason}",
    tooBig: "This HDR merge needs ~{size} MB of processing memory — beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This HDR merge needs ~{size} MB of processing memory — beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution HDR merge",
    runAfterFailure: "Run the full-resolution HDR merge — it uses more resolution and can succeed where the preview failed",
  },
  pano: {
    name: "Panorama",
    tooFew: "Select at least {count} photos for the panorama.",
    saved: "Panorama saved as {filename}.",
    failed: "Panorama failed: {reason}",
    tooBig: "This panorama needs ~{size} MB of processing memory — beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
    tooBigAtAny: "This panorama needs ~{size} MB of processing memory — beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
    run: "Run the full-resolution panorama",
    runAfterFailure: "Run the full-resolution panorama — it uses more resolution and can succeed where the preview failed",
  },
};

/** Every message `say` is asked for, the modes' included. */
export const MESSAGES: readonly string[] = [
  // The run and the preview, on the main thread
  "{mode} — {step}",
  "Stacking Tools is already working on a merge.",
  "Preparing…",
  "Rendering source photos…",
  "Rendering {done}/{total}",
  "Rendering sources {done}/{total}…",
  "Preparing preview…",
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
  "Couldn't write {filename} to the source folder — it may be read-only (e.g. a memory card). {reason}",
  // The worker's steps
  "Loading image engine (first run)…",
  "Decoding sources…",
  "Decoding {done}/{total}",
  "Encoding output…",
  "Done",
  "Aligning and fusing…",
  "Some frames could not be auto-aligned — used as shot",
  "{count} frame(s) couldn't be aligned — used as shot",
  "Fusing frame {done}/{total}",
  "Weighting frame {done}/{total}",
  "Aligning exposures…",
  "Removing ghosts…",
  "Recovering radiance…",
  "Fusing exposures…",
  "Finishing…",
  "Detecting overlaps…",
  "Matching frames…",
  "Matching {done}/{total}",
  "Refining alignment…",
  "Alignment is approximate — expect soft overlaps",
  "Balancing exposure…",
  "Matching exposures…",
  "Finding seams…",
  "Blending {done}/{total}",
  "Collapsing blend…",
  "Assembling…",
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
  "After alignment the panorama canvas is {size} MP — too large to blend in memory. Try the Feather blend, or a lower Working resolution.",
  "After alignment the panorama canvas is {size} MP — too large to blend in memory. Lower the Working resolution and try again.",
  "This panorama would be {width} px wide — too wide to blend even in strips. Lower the Working resolution or split the row.",
  "This panorama would be ~{width} px wide — too wide to blend even in strips. Lower the Working resolution or split the row.",
  ...Object.values(MODE_TEXT).flatMap((text) => Object.values(text)),
];

/** The messages in the language `t` speaks, placeholders left in, for a run
 *  to bring to the worker. */
export function templates(t: Translate): Record<string, string> {
  return Object.fromEntries(MESSAGES.map((key) => [key, t(key)]));
}
