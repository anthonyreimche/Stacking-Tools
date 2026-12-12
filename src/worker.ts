// Dedicated-worker entry (bundled to dist/worker.js as a classic IIFE script).
//
// WHY A WORKER: OpenCV.js's Embind glue generates its binding invokers with
// new Function() — string-eval'd JS the renderer CSP (script-src 'self'
// 'wasm-unsafe-eval') forbids. A classic dedicated worker loaded from its own
// same-origin URL gets its CSP from ITS OWN response headers (core only sets a
// CSP header on HTML), so OpenCV initializes cleanly here — no app CSP change,
// no 'unsafe-eval' in the renderer. As a bonus the heavy decode/align/fuse work
// leaves the UI thread entirely.
//
// Sources are 16-bit PNG renders, decoded by png.ts (a canvas would quantize
// them to 8 bits) and resampled to working size before they enter the heap.
//
// Protocol (all structured-clone-safe):
//   in : { type: "run", vendorUrl, inputs: StackInput[], opts: StackOptions, messages }
//   out: { type: "progress", frac, msg }
//      | { type: "done", blob, thumbnail, width, height, format }
//      | { type: "error", message }
// Runs are serialized by the caller's busy guard; one in flight at a time.

import type { CV, Mat } from "./cv.ts";
import { runStack, type StackInput, type PipelineIO } from "./pipeline.ts";
import type { StackOptions } from "./plan.ts";
import { decodeSourceRegion } from "./io.ts";
import { to8BitProxy } from "./depth.ts";
import { say, setTemplates } from "./messages.ts";

// Worker globals (tsconfig uses the DOM lib; declare the worker-only surface).
declare function importScripts(...urls: string[]): void;
declare function postMessage(message: unknown, transfer?: Transferable[]): void;

/** The worker's global scope as far as OpenCV goes: evaluating the vendored
 *  UMD with importScripts defines `cv` on it, either the module or (MODULARIZE
 *  build) a promise of it. */
interface OpenCvScope {
  cv?: CV | PromiseLike<CV>;
}

const scope = self as unknown as OpenCvScope;

const isThenable = (v: object): v is PromiseLike<CV> => "then" in v && typeof v.then === "function";

export interface RunMessage {
  type: "run";
  /** Absolute URL of the vendored OpenCV runtime (computed on the main thread). */
  vendorUrl: string;
  inputs: StackInput[];
  opts: StackOptions;
  /** The worker's messages in the language in use, placeholders left in. */
  messages: Record<string, string>;
}

let cvPromise: Promise<CV> | null = null;

/** Load (once) and initialize OpenCV inside the worker. */
function ensureCV(vendorUrl: string): Promise<CV> {
  if (cvPromise) return cvPromise;
  cvPromise = (async () => {
    importScripts(vendorUrl); // synchronous; evaluates the UMD into self.cv
    const defined = scope.cv;
    if (!defined) throw new Error("OpenCV loaded but did not define cv");
    const mod: CV = isThenable(defined) ? await defined : defined; // MODULARIZE build
    if (typeof mod.Mat !== "function") {
      // Classic build: wait for the Emscripten runtime to finish initializing.
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(
          () => reject(new Error("OpenCV runtime failed to initialize within 60s")),
          60_000,
        );
        const poll = setInterval(() => {
          if (typeof mod.Mat === "function") {
            clearInterval(poll);
            clearTimeout(timer);
            resolve();
          }
        }, 30);
        try {
          mod.onRuntimeInitialized = () => {
            clearInterval(poll);
            clearTimeout(timer);
            resolve();
          };
        } catch {
          /* frozen module — the poll covers it */
        }
      });
    }
    scope.cv = mod;
    return mod;
  })().catch((err) => {
    cvPromise = null; // allow a retry on the next run
    throw err instanceof Error ? err : new Error(String(err));
  });
  return cvPromise;
}

/** Turn whatever OpenCV threw into a human-readable message. cv::Exception
 *  arrives in JS as a NUMBER (a wasm heap pointer) — cv.exceptionFromPtr
 *  translates it. Allocation failures come as abort/OOM RuntimeErrors. */
function describeError(err: unknown): string {
  let msg: string;
  if (typeof err === "number") {
    // cv::Exception crosses into JS as a wasm heap pointer.
    const cv = scope.cv;
    msg = `OpenCV error #${err}`;
    try {
      if (cv && !isThenable(cv) && typeof cv.exceptionFromPtr === "function") {
        const ex: { msg?: string } | undefined = cv.exceptionFromPtr(err);
        if (ex?.msg) msg = `OpenCV: ${ex.msg}`;
      }
    } catch {
      /* keep the numeric form */
    }
  } else {
    msg = (err as Error)?.message ?? String(err);
  }
  // Allocator-level failures only — pipeline errors (preflight, canvas check)
  // carry their own, more specific advice and must pass through untouched.
  if (/insufficient memory|outofmemory|failed to allocate|cannot enlarge memory|out of memory|aborted/i.test(msg))
    return say("Ran out of processing memory. Lower the Working resolution in the Stacking panel (Output section) and try again.");
  return msg;
}

function makeIO(cv: CV): PipelineIO {
  return {
    async decodeRows(input, syWork, shWork, workW, workH) {
      // Working rows → full-resolution source rows.
      const fullH = input.height || workH;
      const fullW = input.width || workW;
      const scale = fullH / workH;
      const syFull = Math.max(0, Math.floor(syWork * scale));
      const shFull = Math.min(fullH - syFull, Math.max(1, Math.ceil(shWork * scale)));
      return decodeSourceRegion(cv, input.blob, syFull, shFull, workW, shWork);
    },
    async decodeSmall(input, edge) {
      const fullW = input.width || 1;
      const fullH = input.height || 1;
      const s = edge / Math.max(fullW, fullH);
      const outW = Math.max(8, Math.round(fullW * Math.min(1, s)));
      const outH = Math.max(8, Math.round(fullH * Math.min(1, s)));
      const small = await decodeSourceRegion(cv, input.blob, 0, fullH, outW, outH);
      const proxy = to8BitProxy(cv, small);
      small.delete();
      return proxy;
    },
    emitStrip(y, h, w, rgb16) {
      postMessage({ type: "strip", y, h, w, data: rgb16 }, [rgb16.buffer]);
    },
  };
}

self.onmessage = async (e: MessageEvent) => {
  const m = e.data as RunMessage;
  if (!m || m.type !== "run") return;
  setTemplates(m.messages);
  const progress = (frac: number, msg: string) =>
    postMessage({ type: "progress", frac, msg });
  try {
    if (!cvPromise) progress(0, say("Loading image engine (first run)…"));
    const cv = await ensureCV(m.vendorUrl);
    const result = await runStack(cv, m.inputs, m.opts, progress, makeIO(cv));
    if ("kind" in result) {
      postMessage({ type: "done-strips", width: result.width, height: result.height, quarterTurn: result.quarterTurn });
    } else {
      postMessage({
        type: "done",
        blob: result.blob,
        thumbnail: result.thumbnail,
        width: result.width,
        height: result.height,
        format: result.format,
      });
    }
  } catch (err) {
    postMessage({ type: "error", message: describeError(err) });
  }
};
