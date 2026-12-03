// Small shared helpers (DOM-free so the algorithm modules stay Node-testable).

/** Yield to the event loop so long cv runs don't freeze the UI / let progress
 *  paint. A macrotask (setTimeout 0) is enough to unblock a render frame. */
export function tick(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Display gamma the pipeline assumes for photometric math. Under a pure power
 *  law, a linear-light gain g is exactly a gamma-space multiply by g^(1/2.2) —
 *  the sRGB toe deviation is negligible at panorama-blending precision. */
export const EXPOSURE_GAMMA = 2.2;

/** True when the shutter speeds spread at least 1.5× (about half a stop): an
 *  exposure bracket rather than repeats of one exposure. Missing or
 *  non-positive times are ignored. */
export function isExposureBracket(seconds: readonly (number | null | undefined)[]): boolean {
  const secs = seconds.filter((s): s is number => s != null && isFinite(s) && s > 0);
  if (secs.length < 2) return false;
  return Math.max(...secs) / Math.min(...secs) >= 1.5;
}

/** Linear exposure of a frame relative to (1 s, f/1, ISO 100): t·(ISO/100)/N².
 *  Two frames of the same scene render with brightness in this ratio, so it is
 *  the exact compensation for an auto-exposure sweep. `seconds` is the shutter
 *  (api.library.shutterSeconds). Null when EXIF is incomplete. */
export function exposureFromExif(
  seconds: number | null | undefined,
  aperture: number | undefined,
  iso: number | undefined,
): number | null {
  if (seconds == null || seconds <= 0 || !aperture || !iso || aperture <= 0 || iso <= 0) return null;
  return (seconds * (iso / 100)) / (aperture * aperture);
}
