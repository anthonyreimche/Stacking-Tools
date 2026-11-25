// Bundle the extension to a single self-contained ESM file (dist/index.js) with
// esbuild, and vendor the OpenCV.js runtime alongside it (dist/vendor/opencv.js).
//
// The entry is TSX: esbuild transpiles TypeScript and compiles JSX to h(...) calls
// (jsxFactory "h", fragments "React.Fragment"). The extension never imports React —
// it uses the app's instance via api.react at activate() — so nothing is external
// and the bundle resolves to one file.
//
// OpenCV.js is NOT bundled into index.js (it's a 13 MB UMD module with an inlined
// wasm blob). Instead it's copied verbatim into dist/vendor/ and loaded at runtime
// from the extension's own same-origin URL (see src/cv-loader.ts) — that keeps the
// main bundle small and sidesteps esbuild trying to parse the wasm payload.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const extDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));

// 1. Bundle the main extension module (ESM, dynamic-imported by the host).
await build({
  entryPoints: [path.join(extDir, "src", "index.tsx")],
  outfile: path.join(extDir, "dist", "index.js"),
  bundle: true,
  format: "esm",
  target: "es2022",
  jsxFactory: "h",
  jsxFragment: "React.Fragment",
  legalComments: "inline",
});

// 2. Bundle the processing worker (classic IIFE script — OpenCV's Embind needs
// new Function(), so it runs in a dedicated worker outside the renderer CSP).
await build({
  entryPoints: [path.join(extDir, "src", "worker.ts")],
  outfile: path.join(extDir, "dist", "worker.js"),
  bundle: true,
  format: "iife",
  target: "es2022",
  legalComments: "inline",
});

// 3. Vendor the OpenCV runtime.
const cvSrc = path.join(
  extDir,
  "node_modules",
  "@techstark",
  "opencv-js",
  "dist",
  "opencv.js",
);
const cvDestDir = path.join(extDir, "dist", "vendor");
const cvDest = path.join(cvDestDir, "opencv.js");
if (!fs.existsSync(cvSrc)) {
  console.error(
    `[stacking-tools] OpenCV runtime not found at ${cvSrc}\n` +
      `Run "npm install" first (it pulls @techstark/opencv-js).`,
  );
  process.exit(1);
}
fs.mkdirSync(cvDestDir, { recursive: true });
fs.copyFileSync(cvSrc, cvDest);
const mb = (fs.statSync(cvDest).size / (1024 * 1024)).toFixed(1);

console.log(`[stacking-tools] built dist/index.js + dist/worker.js`);
console.log(`[stacking-tools] vendored dist/vendor/opencv.js (${mb} MB)`);
