// Small shared helpers (DOM-free so the algorithm modules stay Node-testable).

/** Yield to the event loop so long cv runs don't freeze the UI / let progress
 *  paint. A macrotask (setTimeout 0) is enough to unblock a render frame. */
export function tick(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Parse an EXIF shutter-speed string ("1/250", "0.5", "2", "1/1.6") to seconds,
 *  or null if it isn't a recognizable exposure time. */
export function shutterToSeconds(s: string | undefined): number | null {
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

/** Display gamma the pipeline assumes for photometric math. Under a pure power
 *  law, a linear-light gain g is exactly a gamma-space multiply by g^(1/2.2) —
 *  the sRGB toe deviation is negligible at panorama-blending precision. */
export const EXPOSURE_GAMMA = 2.2;

/** Linear exposure of a frame relative to (1 s, f/1, ISO 100): t·(ISO/100)/N².
 *  Two frames of the same scene render with brightness in this ratio, so it is
 *  the exact compensation for an auto-exposure sweep. Null when EXIF is
 *  incomplete. */
export function exposureFromExif(
  shutter: string | undefined,
  aperture: number | undefined,
  iso: number | undefined,
): number | null {
  const t = shutterToSeconds(shutter);
  if (t == null || !aperture || !iso || aperture <= 0 || iso <= 0) return null;
  return (t * (iso / 100)) / (aperture * aperture);
}
