// Output filename construction. Pure string logic — unit-tested in Node.

export type StackMode = "focus" | "hdr" | "pano";

export const MODE_SUFFIX: Record<StackMode, string> = {
  focus: "focus",
  hdr: "hdr",
  pano: "pano",
};

export const MODE_LABEL: Record<StackMode, string> = {
  focus: "Focus stack",
  hdr: "HDR merge",
  pano: "Panorama",
};

/** Each mode's label as it reads mid-sentence. */
export const MODE_NOUN: Record<StackMode, string> = {
  focus: "focus stack",
  hdr: "HDR merge",
  pano: "panorama",
};

/** Filename without its final extension ("IMG_001.NEF" → "IMG_001"). */
export function stripExt(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(0, i) : name;
}

/** Natural (human) ordering so IMG_2 sorts before IMG_10. */
export function naturalCompare(a: string, b: string): number {
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
}

/** Sort filenames naturally and return them — the assumed capture order for
 *  panoramas and a stable, tidy basis for output naming. */
export function naturalSort(names: string[]): string[] {
  return [...names].sort(naturalCompare);
}

/** Base name for a merged output, e.g. ["IMG_9.jpg","IMG_10.jpg","IMG_11.jpg"]
 *  focus → "IMG_9-IMG_11_focus". Single input keeps just its base + suffix. */
export function outputBaseName(filenames: string[], mode: StackMode): string {
  const bases = naturalSort(filenames).map(stripExt);
  const suffix = MODE_SUFFIX[mode];
  if (bases.length === 0) return `stack_${suffix}`;
  if (bases.length === 1) return `${bases[0]}_${suffix}`;
  const first = bases[0];
  const last = bases[bases.length - 1];
  return `${first}-${last}_${suffix}`;
}

/** Append _2, _3, … until the name (base.ext) doesn't collide with `taken`
 *  (compared case-insensitively, matching typical filesystem behaviour). */
export function uniqueFilename(
  base: string,
  ext: string,
  taken: Set<string>,
): string {
  const lc = new Set([...taken].map((n) => n.toLowerCase()));
  let candidate = `${base}.${ext}`;
  let i = 2;
  while (lc.has(candidate.toLowerCase())) {
    candidate = `${base}_${i}.${ext}`;
    i++;
  }
  return candidate;
}
