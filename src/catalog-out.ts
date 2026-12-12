// Persist a merged result: write the encoded blob next to the source photos and
// add a catalogue record pointing at it, so the stack lands in the Library as a
// first-class photo the user can develop and export like any other.

import type { SafelightAPI, CatalogPhoto } from "./safelight.ts";
import type { StackResult } from "./pipeline.ts";
import { OUTPUT_EXT, OUTPUT_MIME } from "./io.ts";
import { outputBaseName, uniqueFilename, type StackMode } from "./naming.ts";
import { say } from "./messages.ts";

export interface AddResult {
  ok: boolean;
  filename?: string;
  id?: string;
  reason?: string;
}

/** Filenames already present in a folder (from the live catalogue) — the collision
 *  set for a fresh output name. */
function takenNames(api: SafelightAPI, folder: string): Set<string> {
  const photos = api.stores.useCatalogStore.getState().photos;
  const taken = new Set<string>();
  for (const p of photos) if (p.folder === folder) taken.add(p.filename);
  return taken;
}

async function writeFile(
  dir: FileSystemDirectoryHandle,
  filename: string,
  blob: Blob,
): Promise<FileSystemFileHandle> {
  const handle = await dir.getFileHandle(filename, { create: true });
  const writable = await handle.createWritable();
  await writable.write(blob);
  await writable.close();
  return handle;
}

/** Copy the EXIF fields worth carrying onto the merged image. colorTemperature is
 *  important: without it commitEdit assumes 6500K and would regenerate a
 *  warm/yellow preview (see the batch loadEdit as-shot WB note). */
function inheritedExif(src: CatalogPhoto): CatalogPhoto["exif"] {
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
    software: "Safelight Stacking Tools",
  };
}

/** Write the result to disk and register it. `sources` are the input photos (in
 *  any order); the record inherits the first source's folder + camera metadata and
 *  is inserted right after the last selected photo. */
export async function addStackedPhoto(
  api: SafelightAPI,
  sources: CatalogPhoto[],
  result: StackResult,
  mode: StackMode,
): Promise<AddResult> {
  const ref = sources[0];
  const dir = ref.directoryHandle;
  if (!dir)
    return {
      ok: false,
      reason: say("The source photos have no writable folder handle. Open their folder in the Library, then try again."),
    };

  const base = outputBaseName(sources.map((p) => p.filename), mode);
  const ext = OUTPUT_EXT[result.format];
  const filename = uniqueFilename(base, ext, takenNames(api, ref.folder));

  let handle: FileSystemFileHandle;
  try {
    handle = await writeFile(dir, filename, result.blob);
  } catch (e) {
    return {
      ok: false,
      reason: say("Couldn't write {filename} to the source folder — it may be read-only (e.g. a memory card). {reason}", {
        filename,
        reason: (e as Error)?.message ?? "",
      }).trim(),
    };
  }

  const now = Date.now();
  const relPath = ref.folder ? `${ref.folder}/${filename}` : filename;
  const record: CatalogPhoto = {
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
    exif: inheritedExif(ref),
  };

  // Insert right after the last selected source so it appears beside the stack.
  const afterId = sources[sources.length - 1]?.id;
  await api.catalog.addPhotos([record], afterId ? { afterId } : undefined);

  return { ok: true, filename, id: record.id };
}
