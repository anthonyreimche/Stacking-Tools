"use strict";
(() => {
  // src/tiff.ts
  var T_SHORT = 3;
  var T_LONG = 4;
  var T_RATIONAL = 5;
  function encodeTiffRGB(input) {
    const { width: w, height: h, bitsPerSample: bps } = input;
    if (w <= 0 || h <= 0) throw new Error("TIFF: non-positive dimensions");
    const expected = w * h * 3;
    if (input.data.length !== expected)
      throw new Error(
        `TIFF: data length ${input.data.length} != expected ${expected}`
      );
    const bytesPerSample = bps / 8;
    const pixelBytes = expected * bytesPerSample;
    const NUM_ENTRIES = 13;
    const headerSize = 8;
    const ifdSize = 2 + NUM_ENTRIES * 12 + 4;
    const ifdOffset = headerSize;
    let cursor = ifdOffset + ifdSize;
    const bitsPerSampleOff = cursor;
    cursor += 3 * 2;
    const sampleFormatOff = cursor;
    cursor += 3 * 2;
    const xResOff = cursor;
    cursor += 8;
    const yResOff = cursor;
    cursor += 8;
    if (cursor % 2 === 1) cursor += 1;
    const pixelOffset = cursor;
    const total = pixelOffset + pixelBytes;
    const buf = new ArrayBuffer(total);
    const dv = new DataView(buf);
    dv.setUint16(0, 18761, true);
    dv.setUint16(2, 42, true);
    dv.setUint32(4, ifdOffset, true);
    const entries = [
      { tag: 256, type: T_LONG, count: 1, value: w },
      // ImageWidth
      { tag: 257, type: T_LONG, count: 1, value: h },
      // ImageLength
      { tag: 258, type: T_SHORT, count: 3, value: bitsPerSampleOff },
      // BitsPerSample
      { tag: 259, type: T_SHORT, count: 1, value: 1 },
      // Compression = none
      { tag: 262, type: T_SHORT, count: 1, value: 2 },
      // Photometric = RGB
      { tag: 273, type: T_LONG, count: 1, value: pixelOffset },
      // StripOffsets
      { tag: 277, type: T_SHORT, count: 1, value: 3 },
      // SamplesPerPixel
      { tag: 278, type: T_LONG, count: 1, value: h },
      // RowsPerStrip
      { tag: 279, type: T_LONG, count: 1, value: pixelBytes },
      // StripByteCounts
      { tag: 282, type: T_RATIONAL, count: 1, value: xResOff },
      // XResolution
      { tag: 283, type: T_RATIONAL, count: 1, value: yResOff },
      // YResolution
      { tag: 296, type: T_SHORT, count: 1, value: 2 },
      // ResolutionUnit = inch
      { tag: 339, type: T_SHORT, count: 3, value: sampleFormatOff }
      // SampleFormat = uint
    ];
    dv.setUint16(ifdOffset, NUM_ENTRIES, true);
    let p = ifdOffset + 2;
    for (const e of entries) {
      dv.setUint16(p, e.tag, true);
      dv.setUint16(p + 2, e.type, true);
      dv.setUint32(p + 4, e.count, true);
      if (e.type === T_SHORT && e.count === 1) dv.setUint16(p + 8, e.value, true);
      else dv.setUint32(p + 8, e.value, true);
      p += 12;
    }
    dv.setUint32(p, 0, true);
    for (let i = 0; i < 3; i++) dv.setUint16(bitsPerSampleOff + i * 2, bps, true);
    for (let i = 0; i < 3; i++) dv.setUint16(sampleFormatOff + i * 2, 1, true);
    dv.setUint32(xResOff, 72, true);
    dv.setUint32(xResOff + 4, 1, true);
    dv.setUint32(yResOff, 72, true);
    dv.setUint32(yResOff + 4, 1, true);
    if (bps === 16) new Uint16Array(buf, pixelOffset, expected).set(input.data);
    else new Uint8Array(buf, pixelOffset, expected).set(input.data);
    return buf;
  }
  function encodeTiffBlob(input) {
    return new Blob([encodeTiffRGB(input)], { type: "image/tiff" });
  }

  // src/png.ts
  var SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
  var CHANNELS = { 0: 1, 2: 3, 4: 2, 6: 4 };
  var fourCC = (b, o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
  function readChunks(bytes) {
    if (bytes.length < 8 || SIGNATURE.some((v, i) => bytes[i] !== v))
      throw new Error("The source render is not a PNG.");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let header = null;
    const idat = [];
    for (let o = 8; o + 8 <= bytes.length; ) {
      const length = view.getUint32(o);
      const type = fourCC(bytes, o + 4);
      const start = o + 8;
      const end = Math.min(bytes.length, start + length);
      if (type === "IHDR") {
        header = {
          width: view.getUint32(start),
          height: view.getUint32(start + 4),
          bitDepth: bytes[start + 8],
          colourType: bytes[start + 9],
          interlace: bytes[start + 12]
        };
      } else if (type === "IDAT") idat.push(bytes.subarray(start, end));
      else if (type === "IEND") break;
      o = start + length + 4;
    }
    if (!header) throw new Error("Corrupt PNG: no IHDR chunk.");
    return { header, idat };
  }
  function readPngHeader(bytes) {
    return readChunks(bytes).header;
  }
  function paeth(a, b, c) {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  }
  function unfilter(type, cur, prev, bpp) {
    const n = cur.length;
    switch (type) {
      case 0:
        return;
      case 1:
        for (let i = bpp; i < n; i++) cur[i] += cur[i - bpp];
        return;
      case 2:
        for (let i = 0; i < n; i++) cur[i] += prev[i];
        return;
      case 3:
        for (let i = 0; i < bpp; i++) cur[i] += prev[i] >> 1;
        for (let i = bpp; i < n; i++) cur[i] += cur[i - bpp] + prev[i] >> 1;
        return;
      case 4:
        for (let i = 0; i < bpp; i++) cur[i] += prev[i];
        for (let i = bpp; i < n; i++) cur[i] += paeth(cur[i - bpp], prev[i], prev[i - bpp]);
        return;
      default:
        throw new Error(`Corrupt PNG: unknown scanline filter ${type}.`);
    }
  }
  function widen(line, header, out, o) {
    const ch = CHANNELS[header.colourType];
    const grey = ch < 3;
    const sixteen = header.bitDepth === 16;
    for (let x = 0; x < header.width; x++) {
      const s = x * ch;
      for (let c = 0; c < 3; c++) {
        const k = grey ? s : s + c;
        out[o++] = sixteen ? line[k * 2] << 8 | line[k * 2 + 1] : line[k] * 257;
      }
    }
  }
  async function decodePngRows(bytes, y0 = 0, y1) {
    const { header, idat } = readChunks(bytes);
    const { width, height, bitDepth, colourType, interlace } = header;
    if (interlace !== 0) throw new Error("Unsupported PNG: interlaced source renders can't be read.");
    if (!(colourType in CHANNELS)) throw new Error(`Unsupported PNG: colour type ${colourType}.`);
    if (bitDepth !== 8 && bitDepth !== 16) throw new Error(`Unsupported PNG: ${bitDepth}-bit samples.`);
    const end = Math.min(height, y1 ?? height);
    const start = Math.max(0, Math.min(y0, end));
    const bpp = CHANNELS[colourType] * (bitDepth / 8);
    const line = new Uint8Array(1 + width * bpp);
    const cur = line.subarray(1);
    const prev = new Uint8Array(width * bpp);
    const data = new Uint16Array((end - start) * width * 3);
    const reader = new ReadableStream({
      start(controller) {
        for (const part of idat) controller.enqueue(part);
        controller.close();
      }
    }).pipeThrough(new DecompressionStream("deflate")).getReader();
    let y = 0;
    let filled = 0;
    try {
      while (y < end) {
        const { done, value } = await reader.read();
        if (done) break;
        for (let off = 0; off < value.length && y < end; ) {
          const take = Math.min(line.length - filled, value.length - off);
          line.set(value.subarray(off, off + take), filled);
          filled += take;
          off += take;
          if (filled < line.length) continue;
          unfilter(line[0], cur, prev, bpp);
          if (y >= start) widen(cur, header, data, (y - start) * width * 3);
          prev.set(cur);
          filled = 0;
          y++;
        }
      }
    } catch (err) {
      if (err instanceof Error && /Corrupt PNG/.test(err.message)) throw err;
      throw new Error("Corrupt PNG: the image data doesn't inflate.");
    } finally {
      reader.cancel().catch(() => void 0);
    }
    if (y < end) throw new Error("Corrupt PNG: the image data is truncated.");
    return { width, height, bitDepth, data };
  }

  // src/depth.ts
  function to255Scale(cv, m) {
    return m.depth() === cv.CV_16U ? 1 / 257 : 1;
  }
  function samplesOf(cv, m) {
    if (m.depth() === cv.CV_16U) return m.data16U;
    if (m.depth() === cv.CV_32F) return m.data32F;
    return m.data;
  }
  function toFloat255(cv, m, gain = 1) {
    const out = new cv.Mat();
    m.convertTo(out, cv.CV_32F, gain * to255Scale(cv, m));
    return out;
  }
  function to8BitProxy(cv, m, gain = 1) {
    const out = new cv.Mat();
    m.convertTo(out, cv.CV_8U, gain * to255Scale(cv, m));
    return out;
  }
  function bytesPerPixel(cv, m) {
    const d = m.depth();
    const bytes = d === cv.CV_8U ? 1 : d === cv.CV_16U ? 2 : d === cv.CV_64F ? 8 : 4;
    return bytes * m.channels();
  }
  function rgb16ToMat(cv, data, width, height) {
    const m = new cv.Mat(height, width, cv.CV_16UC3);
    m.data16U.set(data);
    return m;
  }
  function cappedSize(width, height, cap) {
    const long = Math.max(width, height);
    if (!cap || long <= cap) return { width, height };
    const s = cap / long;
    return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
  }
  function footprints(n, m) {
    const step = n / m;
    const first = new Int32Array(m);
    const weights = [];
    for (let i = 0; i < m; i++) {
      const a = i * step;
      const b = Math.min(n, (i + 1) * step);
      const i0 = Math.floor(a);
      const i1 = Math.max(i0 + 1, Math.ceil(b));
      const w = new Float64Array(i1 - i0);
      for (let k = i0; k < i1; k++) w[k - i0] = (Math.min(b, k + 1) - Math.max(a, k)) / (b - a);
      first[i] = i0;
      weights.push(w);
    }
    return { first, weights };
  }
  function resampleArea(src, sw, sh, dw, dh) {
    if (sw === dw && sh === dh) return src.slice();
    const fx = footprints(sw, dw);
    const fy = footprints(sh, dh);
    const out = new Uint16Array(dw * dh * 3);
    const cache = /* @__PURE__ */ new Map();
    const sourceRow = (y) => {
      const hit = cache.get(y);
      if (hit) return hit;
      const row = new Float64Array(dw * 3);
      const base = y * sw * 3;
      for (let x = 0; x < dw; x++) {
        const w = fx.weights[x];
        let s = base + fx.first[x] * 3;
        let r = 0;
        let g = 0;
        let b = 0;
        for (let k = 0; k < w.length; k++, s += 3) {
          r += w[k] * src[s];
          g += w[k] * src[s + 1];
          b += w[k] * src[s + 2];
        }
        row[x * 3] = r;
        row[x * 3 + 1] = g;
        row[x * 3 + 2] = b;
      }
      if (cache.size >= 2) cache.delete(cache.keys().next().value);
      cache.set(y, row);
      return row;
    };
    const acc = new Float64Array(dw * 3);
    for (let y = 0; y < dh; y++) {
      acc.fill(0);
      const w = fy.weights[y];
      for (let k = 0; k < w.length; k++) {
        const row = sourceRow(fy.first[y] + k);
        for (let i = 0; i < acc.length; i++) acc[i] += w[k] * row[i];
      }
      const o = y * dw * 3;
      for (let i = 0; i < acc.length; i++) out[o + i] = Math.min(65535, Math.max(0, Math.round(acc[i])));
    }
    return out;
  }

  // src/io.ts
  var OUTPUT_MIME = {
    tiff16: "image/tiff",
    png: "image/png",
    jpeg: "image/jpeg"
  };
  async function decodeSourceRegion(cv, blob, sy, sh, outW, outH) {
    const rows = await decodePngRows(new Uint8Array(await blob.arrayBuffer()), sy, sy + sh);
    const h = rows.data.length / (rows.width * 3);
    const data = rows.width === outW && h === outH ? rows.data : resampleArea(rows.data, rows.width, h, outW, outH);
    return rgb16ToMat(cv, data, outW, outH);
  }
  async function loadFrame16(cv, blob, cap) {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const { width, height } = readPngHeader(bytes);
    const out = cappedSize(width, height, cap);
    const rows = await decodePngRows(bytes);
    const data = out.width === width && out.height === height ? rows.data : resampleArea(rows.data, width, height, out.width, out.height);
    return rgb16ToMat(cv, data, out.width, out.height);
  }
  function fitLongEdge(cv, mat, maxLong) {
    const long = Math.max(mat.rows, mat.cols);
    if (!maxLong || long <= maxLong) return { mat, scale: 1, owned: false };
    const scale = maxLong / long;
    const dst = new cv.Mat();
    const size = new cv.Size(
      Math.max(1, Math.round(mat.cols * scale)),
      Math.max(1, Math.round(mat.rows * scale))
    );
    cv.resize(mat, dst, size, 0, 0, cv.INTER_AREA);
    return { mat: dst, scale, owned: true };
  }
  function toRGBA8(cv, mat) {
    let src = mat;
    let tmp = null;
    if (mat.depth() !== cv.CV_8U) {
      tmp = new cv.Mat();
      mat.convertTo(tmp, cv.CV_8U);
      src = tmp;
    }
    const rgba = new cv.Mat();
    const ch = src.channels();
    if (ch === 4) {
      src.copyTo(rgba);
    } else if (ch === 3) {
      cv.cvtColor(src, rgba, cv.COLOR_RGB2RGBA);
    } else {
      const rgb = new cv.Mat();
      cv.cvtColor(src, rgb, cv.COLOR_GRAY2RGB);
      cv.cvtColor(rgb, rgba, cv.COLOR_RGB2RGBA);
      rgb.delete();
    }
    tmp?.delete();
    return rgba;
  }
  function matToImageData(cv, mat) {
    const rgba = toRGBA8(cv, mat);
    try {
      return new ImageData(
        new Uint8ClampedArray(rgba.data),
        rgba.cols,
        rgba.rows
      );
    } finally {
      rgba.delete();
    }
  }
  function matToRGB16(cv, mat) {
    let rgb = mat;
    let tmp = null;
    if (mat.channels() === 4) {
      tmp = new cv.Mat();
      cv.cvtColor(mat, tmp, cv.COLOR_RGBA2RGB);
      rgb = tmp;
    }
    const u16 = new cv.Mat();
    rgb.convertTo(u16, cv.CV_16UC3, 257);
    const out = new Uint16Array(u16.data16U);
    const width = u16.cols;
    const height = u16.rows;
    u16.delete();
    tmp?.delete();
    return { data: out, width, height };
  }
  async function imageDataToBlob(img, type, quality) {
    const canvas = new OffscreenCanvas(img.width, img.height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable for encode");
    ctx.putImageData(img, 0, 0);
    return canvas.convertToBlob({ type, quality });
  }
  async function encodeOutput(cv, mat, format, quality = 0.92) {
    if (format === "tiff16") {
      const { data, width, height } = matToRGB16(cv, mat);
      return encodeTiffBlob({ data, width, height, bitsPerSample: 16 });
    }
    const img = matToImageData(cv, mat);
    return imageDataToBlob(img, OUTPUT_MIME[format], quality);
  }
  async function makeThumbnailBlob(cv, mat, maxSize = 768) {
    const { mat: small, owned } = fitLongEdge(cv, mat, maxSize);
    try {
      const img = matToImageData(cv, small);
      return imageDataToBlob(img, "image/jpeg", 0.82);
    } finally {
      if (owned) small.delete();
    }
  }

  // src/mem.ts
  function deepClone(cv, m) {
    const out = new cv.Mat();
    m.copyTo(out);
    return out;
  }
  function freeAll(...mats) {
    for (const m of mats) {
      try {
        if (m && !m.isDeleted()) m.delete();
      } catch {
      }
    }
  }

  // src/align.ts
  function toGray(cv, mat) {
    const gray = new cv.Mat();
    const ch = mat.channels();
    if (ch === 1) mat.copyTo(gray);
    else if (ch === 4) cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
    else cv.cvtColor(mat, gray, cv.COLOR_RGB2GRAY);
    if (gray.depth() !== cv.CV_8U) {
      const u8 = new cv.Mat();
      gray.convertTo(u8, cv.CV_8U, to255Scale(cv, gray));
      gray.delete();
      return u8;
    }
    return gray;
  }
  function normalizeForFeatures(cv, gray) {
    const clahe = new cv.CLAHE(3, new cv.Size(8, 8));
    const out = new cv.Mat();
    clahe.apply(gray, out);
    clahe.delete();
    return out;
  }
  function detectFeatures(cv, gray, nfeatures = 4e3) {
    const orb = new cv.ORB(nfeatures);
    const kp = new cv.KeyPointVector();
    const desc = new cv.Mat();
    const mask = new cv.Mat();
    orb.detectAndCompute(gray, mask, kp, desc);
    mask.delete();
    if (typeof orb.delete === "function") orb.delete();
    return { kp, desc };
  }
  function freeFeatures(f) {
    try {
      f.kp.delete();
    } catch {
    }
    freeAll(f.desc);
  }
  function matchFeatures(cv, descA, descB, ratio = 0.75) {
    if (descA.empty() || descB.empty() || descA.rows < 2 || descB.rows < 2)
      return [];
    const bf = new cv.BFMatcher(cv.NORM_HAMMING, false);
    const knn = new cv.DMatchVectorVector();
    bf.knnMatch(descA, descB, knn, 2);
    const out = [];
    for (let i = 0; i < knn.size(); i++) {
      const pair = knn.get(i);
      if (pair.size() < 2) {
        pair.delete();
        continue;
      }
      const m = pair.get(0);
      const n = pair.get(1);
      if (m.distance < ratio * n.distance)
        out.push({ qi: m.queryIdx, ti: m.trainIdx, distance: m.distance });
      pair.delete();
    }
    knn.delete();
    if (typeof bf.delete === "function") bf.delete();
    return out;
  }
  function matchedPointMats(cv, kpA, kpB, matches) {
    const n = matches.length;
    const srcPts = new cv.Mat(n, 1, cv.CV_32FC2);
    const dstPts = new cv.Mat(n, 1, cv.CV_32FC2);
    const s = srcPts.data32F;
    const d = dstPts.data32F;
    for (let i = 0; i < n; i++) {
      const a = kpA.get(matches[i].qi).pt;
      const b = kpB.get(matches[i].ti).pt;
      s[i * 2] = a.x;
      s[i * 2 + 1] = a.y;
      d[i * 2] = b.x;
      d[i * 2 + 1] = b.y;
    }
    return { srcPts, dstPts };
  }
  function findHomographyRansac(cv, srcPts, dstPts, ransacThresh = 3) {
    if (srcPts.rows < 4 || dstPts.rows < 4) return null;
    const mask = new cv.Mat();
    const H = cv.findHomography(srcPts, dstPts, cv.RANSAC, ransacThresh, mask);
    if (!H || H.empty() || H.rows !== 3 || H.cols !== 3) {
      freeAll(H, mask);
      return null;
    }
    let inliers = 0;
    for (let i = 0; i < mask.rows; i++) if (mask.data[i]) inliers++;
    const total = mask.rows;
    mask.delete();
    return { H, inliers, total };
  }
  function matmul3(cv, a, b) {
    const out = new cv.Mat();
    const empty = new cv.Mat();
    cv.gemm(a, b, 1, empty, 0, out, 0);
    empty.delete();
    return out;
  }
  function homographyBetween(cv, refGray, movGray, opts = {}) {
    const fRef = detectFeatures(cv, refGray, opts.nfeatures ?? 4e3);
    const fMov = detectFeatures(cv, movGray, opts.nfeatures ?? 4e3);
    try {
      const matches = matchFeatures(cv, fMov.desc, fRef.desc, opts.ratio ?? 0.75);
      if (matches.length < 8) return null;
      const { srcPts, dstPts } = matchedPointMats(cv, fMov.kp, fRef.kp, matches);
      try {
        return findHomographyRansac(cv, srcPts, dstPts, opts.ransacThresh ?? 3);
      } finally {
        freeAll(srcPts, dstPts);
      }
    } finally {
      freeFeatures(fRef);
      freeFeatures(fMov);
    }
  }
  function warpPerspectiveTo(cv, img, H, refW, refH, interpolation) {
    const out = new cv.Mat();
    cv.warpPerspective(
      img,
      out,
      H,
      new cv.Size(refW, refH),
      interpolation ?? cv.INTER_LINEAR,
      cv.BORDER_CONSTANT,
      new cv.Scalar(0, 0, 0, 0)
    );
    return out;
  }
  var AFFINE_IDENTITY = [1, 0, 0, 0, 1, 0];
  function affineInverse(m) {
    const det = m[0] * m[4] - m[1] * m[3];
    return [
      m[4] / det,
      -m[1] / det,
      (m[1] * m[5] - m[4] * m[2]) / det,
      -m[3] / det,
      m[0] / det,
      (m[3] * m[2] - m[0] * m[5]) / det
    ];
  }
  function affineCompose(a, b) {
    return [
      a[0] * b[0] + a[1] * b[3],
      a[0] * b[1] + a[1] * b[4],
      a[0] * b[2] + a[1] * b[5] + a[2],
      a[3] * b[0] + a[4] * b[3],
      a[3] * b[1] + a[4] * b[4],
      a[3] * b[2] + a[4] * b[5] + a[5]
    ];
  }
  var ECC_MIN_CC = 0.35;
  var ECC_FINE_EDGE = 1200;
  var ECC_COARSE_EDGE = 120;
  function alignAffineECC(cv, refGray, movGray, init = AFFINE_IDENTITY) {
    const long = Math.max(refGray.cols, refGray.rows);
    const scales = [];
    for (let s = Math.min(1, ECC_FINE_EDGE / long); long * s >= ECC_COARSE_EDGE; s /= 2) scales.push(s);
    scales.reverse();
    if (!scales.length) scales.push(1);
    let M = init.slice();
    let cc = 0;
    for (const s of scales) {
      const r = new cv.Mat();
      const m = new cv.Mat();
      if (s < 1) {
        const size = new cv.Size(
          Math.max(8, Math.round(refGray.cols * s)),
          Math.max(8, Math.round(refGray.rows * s))
        );
        cv.resize(refGray, r, size, 0, 0, cv.INTER_AREA);
        cv.resize(movGray, m, size, 0, 0, cv.INTER_AREA);
      } else {
        refGray.copyTo(r);
        movGray.copyTo(m);
      }
      const inv = affineInverse(M);
      const warp = new cv.Mat(2, 3, cv.CV_32F);
      warp.data32F.set([inv[0], inv[1], inv[2] * s, inv[3], inv[4], inv[5] * s]);
      const mask = new cv.Mat();
      try {
        const crit = new cv.TermCriteria(cv.TermCriteria_EPS | cv.TermCriteria_COUNT, 60, 1e-6);
        cc = cv.findTransformECC(r, m, warp, cv.MOTION_AFFINE, crit, mask, 5);
        const w = warp.data32F;
        M = affineInverse([w[0], w[1], w[2] / s, w[3], w[4], w[5] / s]);
      } catch {
        return null;
      } finally {
        freeAll(r, m, warp, mask);
      }
    }
    if (!(cc >= ECC_MIN_CC) || M.some((v) => !isFinite(v))) return null;
    return { M, cc };
  }

  // src/pyramid.ts
  function pyramidLevels(width, height, requested = 32) {
    let n = 0;
    let w = width;
    let h = height;
    while (w >= 8 && h >= 8 && n < requested) {
      w = Math.ceil(w / 2);
      h = Math.ceil(h / 2);
      n++;
    }
    return Math.max(1, n);
  }
  function buildGaussian(cv, src, levels) {
    const g = [];
    const base = new cv.Mat();
    if (src.depth() === cv.CV_32F) src.copyTo(base);
    else src.convertTo(base, cv.CV_32F);
    g.push(base);
    for (let i = 0; i < levels; i++) {
      const down = new cv.Mat();
      cv.pyrDown(g[i], down);
      g.push(down);
    }
    return g;
  }
  function buildLaplacian(cv, src, levels) {
    const g = buildGaussian(cv, src, levels);
    const lap = [];
    for (let i = 0; i < levels; i++) {
      const up = new cv.Mat();
      cv.pyrUp(g[i + 1], up, new cv.Size(g[i].cols, g[i].rows));
      const band = new cv.Mat();
      cv.subtract(g[i], up, band);
      up.delete();
      lap.push(band);
    }
    lap.push(g[levels]);
    for (let i = 0; i < levels; i++) g[i].delete();
    return lap;
  }
  function collapse(cv, lap) {
    let cur = lap[lap.length - 1].clone();
    for (let i = lap.length - 2; i >= 0; i--) {
      const up = new cv.Mat();
      cv.pyrUp(cur, up, new cv.Size(lap[i].cols, lap[i].rows));
      const next = new cv.Mat();
      cv.add(up, lap[i], next);
      up.delete();
      cur.delete();
      cur = next;
    }
    return cur;
  }
  function freePyramid(pyr) {
    freeAll(...pyr);
  }

  // src/util.ts
  function tick() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }
  var EXPOSURE_GAMMA = 2.2;
  function isExposureBracket(seconds) {
    const secs = seconds.filter((s) => s != null && isFinite(s) && s > 0);
    if (secs.length < 2) return false;
    return Math.max(...secs) / Math.min(...secs) >= 1.5;
  }
  function exposureFromExif(seconds, aperture, iso) {
    if (seconds == null || seconds <= 0 || !aperture || !iso || aperture <= 0 || iso <= 0) return null;
    return seconds * (iso / 100) / (aperture * aperture);
  }

  // src/messages.ts
  var fill = (text, values) => text.replace(/\{(\w+)\}/g, (token, name) => values?.[name] === void 0 ? token : String(values[name]));
  var english = (key, values) => fill(key, values);
  var translate = english;
  function say(key, values) {
    return translate(key, values);
  }
  function setTemplates(table) {
    translate = (key, values) => fill(table[key] ?? key, values);
  }
  var MODE_TEXT = {
    focus: {
      name: "Focus stack",
      tooFew: "Select at least {count} photos for the focus stack.",
      saved: "Focus stack saved as {filename}.",
      failed: "Focus stack failed: {reason}",
      tooBig: "This focus stack needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
      tooBigAtAny: "This focus stack needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
      run: "Run the full-resolution focus stack",
      runAfterFailure: "Run the full-resolution focus stack \u2014 it uses more resolution and can succeed where the preview failed"
    },
    hdr: {
      name: "HDR merge",
      tooFew: "Select at least {count} photos for the HDR merge.",
      saved: "HDR merge saved as {filename}.",
      failed: "HDR merge failed: {reason}",
      tooBig: "This HDR merge needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
      tooBigAtAny: "This HDR merge needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
      run: "Run the full-resolution HDR merge",
      runAfterFailure: "Run the full-resolution HDR merge \u2014 it uses more resolution and can succeed where the preview failed"
    },
    pano: {
      name: "Panorama",
      tooFew: "Select at least {count} photos for the panorama.",
      saved: "Panorama saved as {filename}.",
      failed: "Panorama failed: {reason}",
      tooBig: "This panorama needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Set Working resolution to {preset} (or lower) and try again.",
      tooBigAtAny: "This panorama needs ~{size} MB of processing memory \u2014 beyond the engine's limit. Select fewer photos or a lower Working resolution and try again.",
      run: "Run the full-resolution panorama",
      runAfterFailure: "Run the full-resolution panorama \u2014 it uses more resolution and can succeed where the preview failed"
    }
  };
  var MESSAGES = [
    // The run and the preview, on the main thread
    "{mode} \u2014 {step}",
    "Stacking Tools is already working on a merge.",
    "Preparing\u2026",
    "Rendering source photos\u2026",
    "Rendering {done}/{total}",
    "Rendering sources {done}/{total}\u2026",
    "Preparing preview\u2026",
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
    "Couldn't write {filename} to the source folder \u2014 it may be read-only (e.g. a memory card). {reason}",
    // The worker's steps
    "Loading image engine (first run)\u2026",
    "Decoding sources\u2026",
    "Decoding {done}/{total}",
    "Encoding output\u2026",
    "Done",
    "Aligning and fusing\u2026",
    "Some frames could not be auto-aligned \u2014 used as shot",
    "{count} frame(s) couldn't be aligned \u2014 used as shot",
    "Fusing frame {done}/{total}",
    "Weighting frame {done}/{total}",
    "Aligning exposures\u2026",
    "Removing ghosts\u2026",
    "Recovering radiance\u2026",
    "Fusing exposures\u2026",
    "Finishing\u2026",
    "Detecting overlaps\u2026",
    "Matching frames\u2026",
    "Matching {done}/{total}",
    "Refining alignment\u2026",
    "Alignment is approximate \u2014 expect soft overlaps",
    "Balancing exposure\u2026",
    "Matching exposures\u2026",
    "Finding seams\u2026",
    "Blending {done}/{total}",
    "Collapsing blend\u2026",
    "Assembling\u2026",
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
    "After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Try the Feather blend, or a lower Working resolution.",
    "After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Lower the Working resolution and try again.",
    "This panorama would be {width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.",
    "This panorama would be ~{width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.",
    ...Object.values(MODE_TEXT).flatMap((text) => Object.values(text))
  ];

  // src/focus.ts
  function selectionEnergy(cv, band) {
    const sq = new cv.Mat();
    cv.multiply(band, band, sq);
    const ch = new cv.MatVector();
    cv.split(sq, ch);
    const [r, g, b] = [ch.get(0), ch.get(1), ch.get(2)];
    const energy = deepClone(cv, r);
    cv.add(energy, g, energy);
    cv.add(energy, b, energy);
    freeAll(r, g, b);
    ch.delete();
    sq.delete();
    cv.GaussianBlur(energy, energy, new cv.Size(3, 3), 0);
    return energy;
  }
  function triple(cv, m) {
    const v = new cv.MatVector();
    v.push_back(m);
    v.push_back(m);
    v.push_back(m);
    const out = new cv.Mat();
    cv.merge(v, out);
    v.delete();
    return out;
  }
  function warpAffineFrame(cv, frame, M, refW, refH) {
    const m23 = new cv.Mat(2, 3, cv.CV_64F);
    m23.data64F.set(M);
    const size = new cv.Size(refW, refH);
    const warped = new cv.Mat();
    cv.warpAffine(frame, warped, m23, size, cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    const solid = new cv.Mat(frame.rows, frame.cols, cv.CV_8UC1, new cv.Scalar(255));
    const coverage = new cv.Mat();
    cv.warpAffine(solid, coverage, m23, size, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
    freeAll(m23, solid);
    return { warped, coverage };
  }
  function makeChainAligner(cv, doAlign) {
    let refGray = null;
    let refW = 0;
    let refH = 0;
    let prevGray = null;
    let cum = null;
    const gainFor = (gray, coverage) => {
      const mine = coverage ? cv.mean(gray, coverage)[0] : cv.mean(gray)[0];
      const ref = coverage ? cv.mean(refGray, coverage)[0] : cv.mean(refGray)[0];
      return mine > 1 ? clamp(ref / mine, 0.5, 2) : 1;
    };
    const toFloat = (rgb, gain) => toFloat255(cv, rgb, gain);
    return {
      setRef(frame) {
        refW = frame.cols;
        refH = frame.rows;
        refGray = toGray(cv, frame);
      },
      reset() {
        prevGray?.delete();
        prevGray = null;
        cum = null;
      },
      next(frame, isRef) {
        if (isRef) {
          const mat2 = toFloat(frame, 1);
          frame.delete();
          return { mat: mat2, coverage: null, warned: false };
        }
        const gray = toGray(cv, frame);
        let M = null;
        let warned = false;
        if (doAlign) {
          const pair = alignAffineECC(cv, prevGray ?? refGray, gray);
          if (pair) M = cum ? affineCompose(cum, pair.M) : pair.M;
          else M = alignAffineECC(cv, refGray, gray)?.M ?? null;
          prevGray?.delete();
          prevGray = gray;
          cum = M;
          warned = !M;
        }
        let mat;
        let coverage = null;
        if (M) {
          const w = warpAffineFrame(cv, frame, M, refW, refH);
          const warpedGray = toGray(cv, w.warped);
          mat = toFloat(w.warped, gainFor(warpedGray, w.coverage));
          coverage = new cv.Mat();
          w.coverage.convertTo(coverage, cv.CV_32FC1, 1 / 255);
          freeAll(w.warped, w.coverage, warpedGray);
        } else {
          mat = toFloat(frame, gainFor(gray, null));
        }
        if (!doAlign) gray.delete();
        frame.delete();
        return { mat, coverage, warned };
      },
      dispose() {
        refGray?.delete();
        prevGray?.delete();
        refGray = prevGray = null;
        cum = null;
      }
    };
  }
  function outwardOrder(n, refIdx) {
    const up = [];
    for (let i = refIdx + 1; i < n; i++) up.push(i);
    const down = [];
    for (let i = refIdx - 1; i >= 0; i--) down.push(i);
    return { order: [refIdx, ...up, ...down], resetAt: 1 + up.length };
  }
  async function fuseDetail(cv, getFrame, n, opts) {
    const refIdx = n >> 1;
    let levels = 0;
    let fused = null;
    const bestEnergy = [];
    let residual = null;
    let residualWeight = null;
    let anyWarn = false;
    const aligner = makeChainAligner(cv, opts.align);
    const { order, resetAt } = outwardOrder(n, refIdx);
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (k === resetAt) aligner.reset();
      const frame = await getFrame(i);
      if (i === refIdx) {
        levels = pyramidLevels(frame.cols, frame.rows);
        aligner.setRef(frame);
      }
      const { mat: f32, coverage, warned } = aligner.next(frame, i === refIdx);
      anyWarn = anyWarn || warned;
      const pyr = buildLaplacian(cv, f32, levels);
      f32.delete();
      const covPyr = coverage ? buildGaussian(cv, coverage, levels) : null;
      coverage?.delete();
      if (!fused) {
        fused = [];
        for (let L = 0; L < levels; L++) {
          fused.push(deepClone(cv, pyr[L]));
          bestEnergy.push(selectionEnergy(cv, pyr[L]));
        }
        residual = deepClone(cv, pyr[levels]);
        residualWeight = new cv.Mat(residual.rows, residual.cols, cv.CV_32FC1, new cv.Scalar(1));
      } else {
        for (let L = 0; L < levels; L++) {
          const energy = selectionEnergy(cv, pyr[L]);
          if (covPyr) {
            const outside = new cv.Mat();
            cv.threshold(covPyr[L], outside, 0.5, 255, cv.THRESH_BINARY_INV);
            const outside8 = new cv.Mat();
            outside.convertTo(outside8, cv.CV_8U);
            energy.setTo(new cv.Scalar(-1), outside8);
            freeAll(outside, outside8);
          }
          const mask = new cv.Mat();
          cv.compare(energy, bestEnergy[L], mask, cv.CMP_GT);
          pyr[L].copyTo(fused[L], mask);
          energy.copyTo(bestEnergy[L], mask);
          freeAll(energy, mask);
        }
        if (covPyr) {
          const w32 = triple(cv, covPyr[levels]);
          const term = new cv.Mat();
          cv.multiply(pyr[levels], w32, term);
          cv.add(residual, term, residual);
          cv.add(residualWeight, covPyr[levels], residualWeight);
          freeAll(w32, term);
        } else {
          cv.add(residual, pyr[levels], residual);
          const one = new cv.Mat(residualWeight.rows, residualWeight.cols, cv.CV_32FC1, new cv.Scalar(1));
          cv.add(residualWeight, one, residualWeight);
          one.delete();
        }
      }
      freePyramid(pyr);
      if (covPyr) freePyramid(covPyr);
      opts.onProgress?.(0.15 + 0.7 * ((k + 1) / order.length), say("Fusing frame {done}/{total}", { done: k + 1, total: n }));
      await tick();
    }
    const w3 = triple(cv, residualWeight);
    const base = new cv.Mat();
    cv.divide(residual, w3, base);
    freeAll(residual, residualWeight, w3);
    fused[levels] = base;
    const result = collapse(cv, fused);
    freePyramid(fused);
    freeAll(...bestEnergy);
    aligner.dispose();
    if (anyWarn)
      opts.onProgress?.(0.9, say("Some frames could not be auto-aligned \u2014 used as shot"));
    return result;
  }
  var SMOOTH_WEIGHT_FLOOR = 1e-6;
  async function fuseSmooth(cv, getFrame, n, opts) {
    const refIdx = n >> 1;
    const ksize = Math.max(3, opts.contrastRadius | 1);
    let weightedSum = null;
    let sumW = null;
    let anyWarn = false;
    const aligner = makeChainAligner(cv, opts.align);
    const { order, resetAt } = outwardOrder(n, refIdx);
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (k === resetAt) aligner.reset();
      const frame = await getFrame(i);
      if (i === refIdx) aligner.setRef(frame);
      const { mat: f32, coverage, warned } = aligner.next(frame, i === refIdx);
      anyWarn = anyWarn || warned;
      const gray = new cv.Mat();
      cv.cvtColor(f32, gray, cv.COLOR_RGB2GRAY);
      const lap = new cv.Mat();
      cv.Laplacian(gray, lap, cv.CV_32F, 3);
      const energy = new cv.Mat();
      cv.multiply(lap, lap, energy);
      const blurred = new cv.Mat();
      cv.GaussianBlur(energy, blurred, new cv.Size(ksize, ksize), 0);
      const w = new cv.Mat();
      blurred.convertTo(w, cv.CV_32F, 1, SMOOTH_WEIGHT_FLOOR);
      blurred.delete();
      if (coverage) cv.multiply(w, coverage, w);
      const w3 = triple(cv, w);
      const contrib = new cv.Mat();
      cv.multiply(f32, w3, contrib);
      if (!weightedSum) {
        weightedSum = deepClone(cv, contrib);
        sumW = deepClone(cv, w);
      } else {
        cv.add(weightedSum, contrib, weightedSum);
        cv.add(sumW, w, sumW);
      }
      freeAll(f32, coverage, gray, lap, energy, w, w3, contrib);
      opts.onProgress?.(0.15 + 0.7 * ((k + 1) / n), say("Weighting frame {done}/{total}", { done: k + 1, total: n }));
      await tick();
    }
    const sumW3 = triple(cv, sumW);
    const result = new cv.Mat();
    cv.divide(weightedSum, sumW3, result);
    freeAll(weightedSum, sumW, sumW3);
    aligner.dispose();
    if (anyWarn)
      opts.onProgress?.(0.9, say("Some frames could not be auto-aligned \u2014 used as shot"));
    return result;
  }
  async function focusStack(cv, getFrame, count, opts) {
    if (count < 2) throw new Error(say("Focus stacking needs at least 2 photos."));
    opts.onProgress?.(0.15, say("Aligning and fusing\u2026"));
    return opts.method === "smooth" ? fuseSmooth(cv, getFrame, count, opts) : fuseDetail(cv, getFrame, count, opts);
  }

  // src/hdr.ts
  function toVector(cv, frames) {
    const v = new cv.MatVector();
    for (const f of frames) v.push_back(f);
    return v;
  }
  function equalizedGray(cv, frame) {
    const gray = toGray(cv, frame);
    const eq = new cv.Mat();
    cv.equalizeHist(gray, eq);
    gray.delete();
    return eq;
  }
  function exposureOrder(cv, frames, times) {
    const idx = frames.map((_, i) => i);
    const usable = times && times.length === frames.length && times.every((t) => t != null && isFinite(t) && t > 0);
    if (usable) return idx.sort((a, b) => times[a] - times[b]);
    const lumas = frames.map((f) => {
      const g = toGray(cv, f);
      const m = cv.mean(g)[0];
      g.delete();
      return m;
    });
    return idx.sort((a, b) => lumas[a] - lumas[b]);
  }
  var MIN_INLIERS = 12;
  function alignExposures(cv, frames, onWarn, release = false) {
    const n = frames.length;
    const refIdx = n >> 1;
    const eq = frames.map((f) => equalizedGray(cv, f));
    const refW = frames[refIdx].cols;
    const refH = frames[refIdx].rows;
    const out = new Array(n);
    out[refIdx] = frames[refIdx].clone();
    let warned = 0;
    for (const dir of [1, -1]) {
      let cum = null;
      for (let i = refIdx + dir; i >= 0 && i < n; i += dir) {
        const pair = homographyBetween(cv, eq[i - dir], eq[i], { nfeatures: 4e3 });
        let H = null;
        if (pair && pair.inliers >= MIN_INLIERS) {
          H = cum ? matmul3(cv, cum, pair.H) : pair.H.clone();
        } else {
          const direct = homographyBetween(cv, eq[refIdx], eq[i], { nfeatures: 4e3 });
          if (direct && direct.inliers >= MIN_INLIERS) H = direct.H.clone();
          if (direct) direct.H.delete();
        }
        if (pair) pair.H.delete();
        cum?.delete();
        cum = H;
        if (H) {
          out[i] = warpPerspectiveTo(cv, frames[i], H, refW, refH, cv.INTER_LINEAR);
        } else {
          out[i] = frames[i].clone();
          warned++;
        }
        if (release) frames[i].delete();
      }
      cum?.delete();
    }
    freeAll(...eq);
    if (warned) onWarn(warned);
    return out;
  }
  var DEGHOST_THRESH = {
    low: 48,
    medium: 32,
    high: 20
  };
  function histogramMatchLUT(src, ref) {
    const hs = new Float64Array(256);
    const hr = new Float64Array(256);
    for (let i = 0; i < src.length; i++) hs[src[i]]++;
    for (let i = 0; i < ref.length; i++) hr[ref[i]]++;
    for (let v = 1; v < 256; v++) {
      hs[v] += hs[v - 1];
      hr[v] += hr[v - 1];
    }
    const totS = hs[255] || 1;
    const totR = hr[255] || 1;
    const fwd = new Uint8Array(256);
    const inv = new Uint8Array(256);
    let j = 0;
    for (let v = 0; v < 256; v++) {
      const q = hs[v] / totS;
      while (j < 255 && hr[j] / totR < q) j++;
      fwd[v] = j;
    }
    j = 0;
    for (let v = 0; v < 256; v++) {
      const q = hr[v] / totR;
      while (j < 255 && hs[j] / totS < q) j++;
      inv[v] = j;
    }
    return { fwd, inv };
  }
  function smoothLUT(lut, radius = 4) {
    const out = new Float32Array(256);
    for (let v = 0; v < 256; v++) {
      let s = 0;
      let c = 0;
      for (let d = -radius; d <= radius; d++) {
        const u = v + d;
        if (u >= 0 && u < 256) {
          s += lut[u];
          c++;
        }
      }
      out[v] = s / c;
    }
    return out;
  }
  function deghostFrames(cv, frames, level) {
    const n = frames.length;
    const refIdx = n >> 1;
    const ref = frames[refIdx];
    const thresh = DEGHOST_THRESH[level];
    const rows = ref.rows;
    const cols = ref.cols;
    const refGray = toGray(cv, ref);
    const refData = new Uint8Array(refGray.data);
    const refGrayF = new cv.Mat();
    refGray.convertTo(refGrayF, cv.CV_32F);
    const refUsable = new cv.Mat();
    cv.threshold(refGray, refUsable, 249, 255, cv.THRESH_BINARY_INV);
    const out = new Array(n);
    out[refIdx] = ref.clone();
    for (let i = 0; i < n; i++) {
      if (i === refIdx) continue;
      const frame = frames[i];
      const frameGray = toGray(cv, frame);
      const frameData = new Uint8Array(frameGray.data);
      const { fwd, inv } = histogramMatchLUT(frameData, refData);
      const matchedArr = new Float32Array(frameData.length);
      for (let p = 0; p < frameData.length; p++) matchedArr[p] = fwd[frameData[p]];
      const matched = cv.matFromArray(rows, cols, cv.CV_32FC1, matchedArr);
      const diff = new cv.Mat();
      cv.absdiff(matched, refGrayF, diff);
      cv.GaussianBlur(diff, diff, new cv.Size(5, 5), 0);
      const motion = new cv.Mat();
      cv.threshold(diff, motion, thresh, 255, cv.THRESH_BINARY);
      const motion8 = new cv.Mat();
      motion.convertTo(motion8, cv.CV_8U);
      const frameUsable = new cv.Mat();
      cv.threshold(frameGray, frameUsable, 249, 255, cv.THRESH_BINARY_INV);
      cv.bitwise_and(motion8, frameUsable, motion8);
      cv.bitwise_and(motion8, refUsable, motion8);
      freeAll(frameGray, matched, diff, motion, frameUsable);
      const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5));
      cv.dilate(motion8, motion8, kernel);
      kernel.delete();
      const alpha = new cv.Mat();
      motion8.convertTo(alpha, cv.CV_32F, 1 / 255);
      motion8.delete();
      cv.GaussianBlur(alpha, alpha, new cv.Size(9, 9), 0);
      const invSmooth = smoothLUT(inv);
      const scaleArr = new Float32Array(refData.length);
      for (let p = 0; p < refData.length; p++) {
        const rl = refData[p];
        scaleArr[p] = rl > 0 ? invSmooth[rl] / rl : 1;
      }
      const scale1 = cv.matFromArray(rows, cols, cv.CV_32FC1, scaleArr);
      const s3v = new cv.MatVector();
      s3v.push_back(scale1);
      s3v.push_back(scale1);
      s3v.push_back(scale1);
      const s3 = new cv.Mat();
      cv.merge(s3v, s3);
      s3v.delete();
      const refF = new cv.Mat();
      ref.convertTo(refF, cv.CV_32FC3);
      const refAtExposure = new cv.Mat();
      cv.multiply(refF, s3, refAtExposure);
      freeAll(scale1, s3, refF);
      const a3v = new cv.MatVector();
      a3v.push_back(alpha);
      a3v.push_back(alpha);
      a3v.push_back(alpha);
      const a3 = new cv.Mat();
      cv.merge(a3v, a3);
      a3v.delete();
      const frameF = new cv.Mat();
      frame.convertTo(frameF, cv.CV_32FC3);
      const one = new cv.Mat(a3.rows, a3.cols, cv.CV_32FC3, new cv.Scalar(1, 1, 1));
      const invA = new cv.Mat();
      cv.subtract(one, a3, invA);
      const keep = new cv.Mat();
      cv.multiply(frameF, invA, keep);
      const repl = new cv.Mat();
      cv.multiply(refAtExposure, a3, repl);
      const mixed = new cv.Mat();
      cv.add(keep, repl, mixed);
      const result = new cv.Mat();
      mixed.convertTo(result, frame.type());
      out[i] = result;
      freeAll(alpha, a3, frameF, refAtExposure, one, invA, keep, repl, mixed);
    }
    freeAll(refGray, refGrayF, refUsable);
    return out;
  }
  function to255(cv, src01) {
    const out = new cv.Mat();
    src01.convertTo(out, cv.CV_32FC3, 255);
    return out;
  }
  function unitFloat(cv, frame) {
    const img = toFloat255(cv, frame);
    img.convertTo(img, cv.CV_32F, 1 / 255);
    return img;
  }
  function mertensWeight(cv, frame) {
    const img = unitFloat(cv, frame);
    const gray = new cv.Mat();
    cv.cvtColor(img, gray, cv.COLOR_RGB2GRAY);
    const ch = new cv.MatVector();
    cv.split(img, ch);
    img.delete();
    const c = [ch.get(0), ch.get(1), ch.get(2)];
    ch.delete();
    const lap = new cv.Mat();
    cv.Laplacian(gray, lap, cv.CV_32F);
    gray.delete();
    const zero = new cv.Mat(lap.rows, lap.cols, cv.CV_32FC1, new cv.Scalar(0));
    const weight = new cv.Mat();
    cv.absdiff(lap, zero, weight);
    freeAll(lap, zero);
    const mean = new cv.Mat();
    cv.add(c[0], c[1], mean);
    cv.add(mean, c[2], mean);
    mean.convertTo(mean, cv.CV_32F, 1 / 3);
    const saturation = new cv.Mat(mean.rows, mean.cols, cv.CV_32FC1, new cv.Scalar(0));
    const term = new cv.Mat();
    for (const channel of c) {
      cv.subtract(channel, mean, term);
      cv.multiply(term, term, term);
      cv.add(saturation, term, saturation);
    }
    mean.delete();
    cv.sqrt(saturation, saturation);
    cv.multiply(weight, saturation, weight);
    saturation.delete();
    for (const channel of c) {
      channel.convertTo(term, cv.CV_32F, 1, -0.5);
      cv.multiply(term, term, term);
      term.convertTo(term, cv.CV_32F, -1 / 0.08);
      cv.exp(term, term);
      cv.multiply(weight, term, weight);
    }
    freeAll(term, ...c);
    weight.convertTo(weight, cv.CV_32F, 1, 1e-12);
    return weight;
  }
  function mertensLevels(width, height) {
    const f = Math.fround;
    return Math.trunc(f(f(Math.log(f(Math.min(width, height)))) / f(Math.log(2))));
  }
  function fuseExposures(cv, frames) {
    const rows = frames[0].rows;
    const cols = frames[0].cols;
    const weightSum = new cv.Mat(rows, cols, cv.CV_32FC1, new cv.Scalar(0));
    for (const f of frames) {
      const w = mertensWeight(cv, f);
      cv.add(weightSum, w, weightSum);
      w.delete();
    }
    const levels = mertensLevels(cols, rows);
    const result = [];
    for (const f of frames) {
      let w = mertensWeight(cv, f);
      cv.divide(w, weightSum, w);
      let g = unitFloat(cv, f);
      for (let L = 0; L <= levels && g && w; L++) {
        let gNext = null;
        let wNext = null;
        if (L < levels) {
          gNext = new cv.Mat();
          cv.pyrDown(g, gNext);
          const up = new cv.Mat();
          cv.pyrUp(gNext, up, new cv.Size(g.cols, g.rows));
          cv.subtract(g, up, g);
          up.delete();
          wNext = new cv.Mat();
          cv.pyrDown(w, wNext);
        }
        const w3 = triple2(cv, w);
        cv.multiply(g, w3, g);
        w3.delete();
        if (result[L]) {
          cv.add(result[L], g, result[L]);
          g.delete();
        } else result[L] = g;
        w.delete();
        g = gNext;
        w = wNext;
      }
    }
    weightSum.delete();
    for (let L = levels; L > 0; L--) {
      const up = new cv.Mat();
      cv.pyrUp(result[L], up, new cv.Size(result[L - 1].cols, result[L - 1].rows));
      cv.add(result[L - 1], up, result[L - 1]);
      freeAll(up, result[L]);
    }
    const out = to255(cv, result[0]);
    result[0].delete();
    return out;
  }
  function triple2(cv, m) {
    const v = new cv.MatVector();
    v.push_back(m);
    v.push_back(m);
    v.push_back(m);
    const out = new cv.Mat();
    cv.merge(v, out);
    v.delete();
    return out;
  }
  var DISPLAY_GAMMA = 2.2;
  var srgbEncode = (v) => v <= 31308e-7 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  function tonemapPhotographic(cv, hdr) {
    const d = hdr.data32F;
    const px = hdr.rows * hdr.cols;
    const Y = new Float32Array(px);
    let logSum = 0;
    let count = 0;
    for (let p = 0; p < px; p++) {
      const y = 0.2126 * d[p * 3] + 0.7152 * d[p * 3 + 1] + 0.0722 * d[p * 3 + 2];
      Y[p] = y;
      if (isFinite(y) && y > 0) {
        logSum += Math.log(1e-4 + y);
        count++;
      }
    }
    const key = 0.18;
    const scale = key / Math.exp(logSum / Math.max(1, count));
    const sample = [];
    for (let p = 0; p < px; p += 7) if (isFinite(Y[p])) sample.push(Y[p] * scale);
    sample.sort((a, b) => a - b);
    const lWhite = Math.max(1.5, sample[Math.floor(sample.length * 0.999)] ?? 1.5);
    const lw2 = lWhite * lWhite;
    const saturation = 0.85;
    const out = new Float32Array(px * 3);
    for (let p = 0; p < px; p++) {
      const y = Y[p];
      if (!(isFinite(y) && y > 0)) continue;
      const l = y * scale;
      const ld = l * (1 + l / lw2) / (1 + l);
      for (let ch = 0; ch < 3; ch++) {
        const ratio = Math.max(0, d[p * 3 + ch] / y);
        const lin = Math.pow(ratio, saturation) * ld;
        out[p * 3 + ch] = srgbEncode(Math.min(1, Math.max(0, lin)));
      }
    }
    return cv.matFromArray(hdr.rows, hdr.cols, cv.CV_32FC3, out);
  }
  function makeTonemap(cv, which) {
    try {
      if (which === "drago" && typeof cv.TonemapDrago === "function")
        return new cv.TonemapDrago(DISPLAY_GAMMA, 0.7, 0.85);
      if (which === "mantiuk" && typeof cv.TonemapMantiuk === "function")
        return new cv.TonemapMantiuk(DISPLAY_GAMMA, 0.7, 1);
    } catch {
    }
    return null;
  }
  function fillBlownHighlights(cv, hdr, frames) {
    const px = hdr.rows * hdr.cols;
    const blown = new Uint8Array(px).fill(1);
    for (const f of frames) {
      const g = toGray(cv, f);
      const gd = g.data;
      for (let p = 0; p < px; p++) if (gd[p] < 250) blown[p] = 0;
      g.delete();
    }
    const d = hdr.data32F;
    let peak = 0;
    for (let p = 0; p < px; p++) {
      if (blown[p]) continue;
      const y = 0.2126 * d[p * 3] + 0.7152 * d[p * 3 + 1] + 0.0722 * d[p * 3 + 2];
      if (isFinite(y) && y > peak) peak = y;
    }
    if (peak <= 0) return;
    for (let p = 0; p < px; p++) {
      if (!blown[p]) continue;
      d[p * 3] = peak;
      d[p * 3 + 1] = peak;
      d[p * 3 + 2] = peak;
    }
  }
  var srgbDecode = (v) => v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  function calibrateResponse(cv, vec, timesMat) {
    const response = new cv.Mat();
    let cal;
    try {
      cal = new cv.CalibrateDebevec(200, 20, false);
    } catch {
      cal = new cv.CalibrateDebevec();
    }
    cal.process(vec, response, timesMat);
    cal.delete?.();
    const d = response.data32F;
    const neutral = new Float32Array(256);
    let monotone = true;
    for (let z = 0; z < 256; z++) {
      const r = d[z * 3];
      const g = d[z * 3 + 1];
      const b = d[z * 3 + 2];
      if (!(r > 0 && g > 0 && b > 0) || !isFinite(r + g + b)) {
        monotone = false;
        break;
      }
      neutral[z] = Math.exp((Math.log(r) + Math.log(g) + Math.log(b)) / 3);
      if (z > 0 && neutral[z] < neutral[z - 1]) monotone = false;
    }
    if (!monotone) for (let z = 0; z < 256; z++) neutral[z] = srgbDecode(z / 255) + 1e-6;
    for (let z = 0; z < 256; z++) {
      d[z * 3] = neutral[z];
      d[z * 3 + 1] = neutral[z];
      d[z * 3 + 2] = neutral[z];
    }
    return response;
  }
  var hatWeight = (z) => Math.min(z, 255 - z);
  function mergeRadianceLinear(frames, scale, response, times) {
    const logResponse = Float64Array.from(response, (v) => Math.log(v));
    const logTimes = times.map((t) => Math.log(t));
    const len = frames[0].length;
    const out = new Float32Array(len);
    const logAt = (z, c) => {
      const k = Math.min(254, Math.floor(z));
      const f = z - k;
      return logResponse[k * 3 + c] * (1 - f) + logResponse[(k + 1) * 3 + c] * f;
    };
    for (let p = 0; p < len; p += 3) {
      let wSum = 0;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = 0; k < frames.length; k++) {
        const d = frames[k];
        const z0 = Math.min(255, Math.max(0, d[p] * scale));
        const z1 = Math.min(255, Math.max(0, d[p + 1] * scale));
        const z2 = Math.min(255, Math.max(0, d[p + 2] * scale));
        const w = (hatWeight(z0) + hatWeight(z1) + hatWeight(z2)) / 3;
        r += w * (logAt(z0, 0) - logTimes[k]);
        g += w * (logAt(z1, 1) - logTimes[k]);
        b += w * (logAt(z2, 2) - logTimes[k]);
        wSum += w;
      }
      out[p] = Math.exp(r / wSum);
      out[p + 1] = Math.exp(g / wSum);
      out[p + 2] = Math.exp(b / wSum);
    }
    return out;
  }
  function mergeRadiance(cv, frames, times, which) {
    const timesMat = new cv.Mat(times.length, 1, cv.CV_32F);
    for (let i = 0; i < times.length; i++) timesMat.data32F[i] = times[i];
    const proxies = frames.map((f) => f.depth() === cv.CV_8U ? f : to8BitProxy(cv, f));
    const vec = toVector(cv, proxies);
    const responseMat = calibrateResponse(cv, vec, timesMat);
    const response = new Float32Array(responseMat.data32F);
    vec.delete();
    freeAll(responseMat, timesMat, ...proxies.filter((m, i) => m !== frames[i]));
    const radiance = mergeRadianceLinear(
      frames.map((f) => samplesOf(cv, f)),
      to255Scale(cv, frames[0]),
      response,
      times
    );
    const hdr = cv.matFromArray(frames[0].rows, frames[0].cols, cv.CV_32FC3, radiance);
    fillBlownHighlights(cv, hdr, frames);
    const tm = makeTonemap(cv, which);
    let ldr;
    if (tm) {
      ldr = new cv.Mat();
      tm.process(hdr, ldr);
      tm.delete?.();
    } else {
      ldr = tonemapPhotographic(cv, hdr);
    }
    hdr.delete();
    const out = to255(cv, ldr);
    ldr.delete();
    return out;
  }
  async function hdrMerge(cv, frames, opts) {
    if (frames.length < 2) throw new Error(say("HDR merge needs at least 2 photos."));
    const order = exposureOrder(cv, frames, opts.exposureTimes);
    const sorted = order.map((k) => frames[k]);
    const times = order.map((k) => opts.exposureTimes?.[k] ?? NaN);
    let aligned = null;
    if (opts.align) {
      opts.onProgress?.(0.25, say("Aligning exposures\u2026"));
      await tick();
      aligned = alignExposures(
        cv,
        sorted,
        (nWarn) => opts.onProgress?.(0.35, say("{count} frame(s) couldn't be aligned \u2014 used as shot", { count: nWarn })),
        opts.release
      );
      if (opts.release) freeAll(...frames);
    }
    let working = aligned ?? sorted;
    let deghosted = null;
    const deghost = opts.deghost ?? "off";
    if (deghost !== "off") {
      opts.onProgress?.(0.4, say("Removing ghosts\u2026"));
      await tick();
      deghosted = deghostFrames(cv, working, deghost);
      if (aligned || opts.release) freeAll(...working);
      aligned = null;
      working = deghosted;
    }
    const haveTimes = times.every((t) => isFinite(t) && t > 0);
    const canRadiance = opts.method === "radiance" && haveTimes && isExposureBracket(times) && typeof cv.CalibrateDebevec === "function";
    opts.onProgress?.(0.5, canRadiance ? say("Recovering radiance\u2026") : say("Fusing exposures\u2026"));
    await tick();
    let result;
    try {
      result = canRadiance ? mergeRadiance(cv, working, times, opts.tonemap) : fuseExposures(cv, working);
    } finally {
      if (aligned) freeAll(...aligned);
      if (deghosted) freeAll(...deghosted);
      if (opts.release) freeAll(...frames);
    }
    opts.onProgress?.(0.9, say("Finishing\u2026"));
    return result;
  }

  // src/rect.ts
  function largestInteriorRect(mask, w, h, threshold = 128) {
    const heights = new Int32Array(w);
    let best = { x: 0, y: 0, w: 0, h: 0 };
    const stack = new Int32Array(w + 1);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++)
        heights[x] = mask[y * w + x] > threshold ? heights[x] + 1 : 0;
      let top = -1;
      for (let x = 0; x <= w; x++) {
        const cur = x < w ? heights[x] : 0;
        while (top >= 0 && heights[stack[top]] >= cur) {
          const hh = heights[stack[top--]];
          const left = top >= 0 ? stack[top] + 1 : 0;
          const ww = x - left;
          if (hh * ww > best.w * best.h)
            best = { x: left, y: y - hh + 1, w: ww, h: hh };
        }
        stack[++top] = x;
      }
    }
    return best;
  }

  // src/photometry.ts
  var X0 = Math.log(0.18);
  var HUBER_LOG = 0.1;
  var TRIM_LOG = 0.3;
  var TRIM_AFTER = 3;
  var ITERATIONS = 10;
  var PRIOR_SLOPE = 0.02;
  var PRIOR_CURVATURE = 0.2;
  var PRIOR_VIGNETTE = 2e-3;
  var SLOPE_RANGE = [0.5, 2];
  var CURVATURE_RANGE = [-0.5, 0.5];
  var VIGNETTE_FLOOR = 0.25;
  var CHANNEL_GAIN_RANGE = [0.8, 1.25];
  var LIFT_TOLERANCE = 4e-3;
  var clampTo = (v, [lo, hi]) => v < lo ? lo : v > hi ? hi : v;
  function evalCurve(c, x) {
    const u = x - X0;
    return c.a + c.b * u + c.c * u * u;
  }
  var LOG_FLOOR = Math.log(VIGNETTE_FLOOR);
  function logV(v, r) {
    const r2 = r * r;
    return Math.max(LOG_FLOOR, v.a * r2 + v.b * r2 * r2);
  }
  function solveDense(m, n) {
    const w = n + 1;
    for (let c = 0; c < n; c++) {
      let piv = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(m[r * w + c]) > Math.abs(m[piv * w + c])) piv = r;
      if (Math.abs(m[piv * w + c]) < 1e-12) return null;
      if (piv !== c)
        for (let k = 0; k < w; k++) {
          const t = m[c * w + k];
          m[c * w + k] = m[piv * w + k];
          m[piv * w + k] = t;
        }
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = m[r * w + c] / m[c * w + c];
        if (f === 0) continue;
        for (let k = c; k < w; k++) m[r * w + k] -= f * m[c * w + k];
      }
    }
    const x = new Float64Array(n);
    for (let r = 0; r < n; r++) x[r] = m[r * w + n] / m[r * w + r];
    return x;
  }
  function fitPhotometry(samples, n, mid, initGain, exifGain) {
    const seed = exifGain && exifGain.length === n && exifGain.every((g) => g != null && g > 0) ? exifGain : initGain;
    const curves = Array.from({ length: n }, (_, i) => ({
      a: X0 + (i === mid ? 0 : Math.log(Math.max(1e-3, seed[i] ?? 1))),
      b: 1,
      c: 0
    }));
    const vig = { a: 0, b: 0 };
    const usable = samples.filter((s) => s.li >= 4 && s.lj >= 4 && s.li <= 252 && s.lj <= 252);
    if (usable.length < 32 || n < 2) return { curves, vignette: vig, mid };
    const xs = usable.map((s) => Math.log(s.li / 255) - X0);
    const ys = usable.map((s) => Math.log(s.lj / 255) - X0);
    const perPair = usable.length / Math.max(1, n - 1);
    const free = (i) => i < mid ? i : i - 1;
    const m = 3 * (n - 1);
    const dim = m + 2;
    const W = dim + 1;
    const curveAt = (c, u) => c.a + c.b * u + c.c * u * u;
    const residual = (k) => {
      const s = usable[k];
      return curveAt(curves[s.i], xs[k]) - logV(vig, s.ri) - (curveAt(curves[s.j], ys[k]) - logV(vig, s.rj));
    };
    const weight = (e, trim) => {
      const ae = Math.abs(e);
      if (trim && ae > TRIM_LOG) return 0;
      return ae > HUBER_LOG ? HUBER_LOG / ae : 1;
    };
    const theta = new Float64Array(dim);
    const row = [];
    for (let iter = 0; iter < ITERATIONS; iter++) {
      const trim = iter >= TRIM_AFTER;
      const N = new Float64Array(dim * W);
      for (let i = 0; i < n; i++) if (i !== mid) theta.set([curves[i].a, curves[i].b, curves[i].c], free(i) * 3);
      theta[m] = vig.a;
      theta[m + 1] = vig.b;
      for (let k = 0; k < usable.length; k++) {
        const s = usable[k];
        const x = xs[k];
        const y = ys[k];
        const di = curves[s.i].b + 2 * curves[s.i].c * x;
        const dj = curves[s.j].b + 2 * curves[s.j].c * y;
        const scale = Math.sqrt(0.5 * (di * di + dj * dj));
        const e = residual(k);
        const r = e / scale;
        const w = weight(r, trim);
        if (w === 0) continue;
        const q = e / (2 * scale * scale * scale);
        row.length = 0;
        if (s.i !== mid) {
          const o = free(s.i) * 3;
          row.push({ k: o, v: 1 / scale }, { k: o + 1, v: x / scale - q * di }, { k: o + 2, v: x * x / scale - 2 * q * di * x });
        }
        if (s.j !== mid) {
          const o = free(s.j) * 3;
          row.push({ k: o, v: -1 / scale }, { k: o + 1, v: -y / scale - q * dj }, { k: o + 2, v: -(y * y) / scale - 2 * q * dj * y });
        }
        const ri2 = s.ri * s.ri;
        const rj2 = s.rj * s.rj;
        row.push({ k: m, v: (rj2 - ri2) / scale }, { k: m + 1, v: (rj2 * rj2 - ri2 * ri2) / scale });
        let cst = r;
        for (const a of row) cst -= a.v * theta[a.k];
        for (const a of row) {
          N[a.k * W + dim] -= w * a.v * cst;
          for (const b of row) N[a.k * W + b.k] += w * a.v * b.v;
        }
      }
      for (let i = 0; i < n; i++) {
        if (i === mid) continue;
        const kb = free(i) * 3 + 1;
        const kc = free(i) * 3 + 2;
        N[kb * W + kb] += PRIOR_SLOPE * perPair;
        N[kb * W + dim] += PRIOR_SLOPE * perPair;
        N[kc * W + kc] += PRIOR_CURVATURE * perPair;
      }
      for (let k = m; k < dim; k++) N[k * W + k] += PRIOR_VIGNETTE * usable.length;
      const sol = solveDense(N, dim);
      if (!sol) break;
      for (let i = 0; i < n; i++) {
        if (i === mid) continue;
        const o = free(i) * 3;
        curves[i] = {
          a: sol[o],
          b: clampTo(sol[o + 1], SLOPE_RANGE),
          c: clampTo(sol[o + 2], CURVATURE_RANGE)
        };
      }
      vig.a = sol[m];
      vig.b = sol[m + 1];
      const corner = vig.a + vig.b;
      if (corner < LOG_FLOOR) {
        const s = LOG_FLOOR / corner;
        vig.a *= s;
        vig.b *= s;
      }
    }
    return { curves, vignette: vig, mid };
  }
  function holdHighlights(model) {
    const white = -X0;
    const lift = Math.max(0, ...model.curves.map((c) => c.a + c.b * white + c.c * white * white));
    if (lift < LIFT_TOLERANCE) return model;
    return { ...model, curves: model.curves.map((c) => ({ ...c, a: c.a - lift })) };
  }
  function vignetteFactor(v, r) {
    return Math.exp(-logV(v, r));
  }
  function lumaTable(curve) {
    const t = new Float32Array(256);
    for (let v = 1; v < 256; v++) {
      const mapped = 255 * Math.exp(evalCurve(curve, Math.log(v / 255)));
      t[v] = Math.max(t[v - 1], mapped);
    }
    return t;
  }
  function lookup(t, l) {
    const c = l <= 0 ? 0 : l >= 255 ? 255 : l;
    const k = Math.floor(c);
    const f = c - k;
    return k >= 255 ? t[255] : t[k] * (1 - f) + t[k + 1] * f;
  }
  var REC601 = [0.299, 0.587, 0.114];
  function fitChannelGains(samples, model, n, mid) {
    const tables = model.curves.map(lumaTable);
    const corrected = (frame, c, l, r) => {
      const f = l > 0.5 ? lookup(tables[frame], l) / l * vignetteFactor(model.vignette, r) : 1;
      return [c[0] * f, c[1] * f, c[2] * f];
    };
    const pairGain = (to, from) => {
      const ratios = [[], [], []];
      for (const s of samples) {
        if (!(s.i === to && s.j === from || s.i === from && s.j === to)) continue;
        const a = s.i === to ? corrected(to, s.ci, s.li, s.ri) : corrected(to, s.cj, s.lj, s.rj);
        const b = s.i === from ? corrected(from, s.ci, s.li, s.ri) : corrected(from, s.cj, s.lj, s.rj);
        for (let ch = 0; ch < 3; ch++)
          if (a[ch] >= 8 && a[ch] <= 248 && b[ch] >= 8 && b[ch] <= 248) ratios[ch].push(a[ch] / b[ch]);
      }
      return ratios.map((rs) => {
        if (rs.length < 64) return 1;
        rs.sort((x, y) => x - y);
        return clampTo(rs[rs.length >> 1], CHANNEL_GAIN_RANGE);
      });
    };
    const gains = new Array(n);
    gains[mid] = [1, 1, 1];
    for (let i = mid + 1; i < n; i++) gains[i] = pairGain(i - 1, i).map((g, ch) => g * gains[i - 1][ch]);
    for (let i = mid - 1; i >= 0; i--) gains[i] = pairGain(i + 1, i).map((g, ch) => g * gains[i + 1][ch]);
    return gains;
  }
  function frameCorrections(model, gains) {
    return model.curves.map((c, i) => ({ table: lumaTable(c), gain: gains[i], vignette: model.vignette }));
  }
  function correctPixels(rgb, radius, fc, scale = 1) {
    const out = new Float32Array(rgb.length);
    const px = rgb.length / 3;
    for (let p = 0; p < px; p++) {
      const r = rgb[p * 3] * scale;
      const g = rgb[p * 3 + 1] * scale;
      const b = rgb[p * 3 + 2] * scale;
      const l = REC601[0] * r + REC601[1] * g + REC601[2] * b;
      let f = 1;
      if (l > 0.5) {
        f = lookup(fc.table, l) / l;
        if (radius) f *= vignetteFactor(fc.vignette, radius[p]);
      }
      out[p * 3] = r * f * fc.gain[0];
      out[p * 3 + 1] = g * f * fc.gain[1];
      out[p * 3 + 2] = b * f * fc.gain[2];
    }
    return out;
  }
  function collectSamples(warps, coverage, radius, stride = 2) {
    const out = [];
    const px = coverage[0].length;
    for (let i = 0; i + 1 < warps.length; i++) {
      const a = warps[i];
      const b = warps[i + 1];
      for (let p = 0; p < px; p += stride) {
        if (coverage[i][p] <= 128 || coverage[i + 1][p] <= 128) continue;
        const ci = [a[p * 3], a[p * 3 + 1], a[p * 3 + 2]];
        const cj = [b[p * 3], b[p * 3 + 1], b[p * 3 + 2]];
        const li = REC601[0] * ci[0] + REC601[1] * ci[1] + REC601[2] * ci[2];
        const lj = REC601[0] * cj[0] + REC601[1] * cj[1] + REC601[2] * cj[2];
        if (li < 4 || li > 252 || lj < 4 || lj > 252) continue;
        out.push({ i, j: i + 1, li, lj, ri: radius[i][p], rj: radius[i + 1][p], ci, cj });
      }
    }
    return out;
  }

  // src/graphcut.ts
  var MaxFlow = class {
    to;
    nxt;
    cap;
    head;
    edges = 0;
    level;
    iter;
    constructor(nodes, maxEdges) {
      this.to = new Int32Array(maxEdges * 2);
      this.nxt = new Int32Array(maxEdges * 2);
      this.cap = new Float64Array(maxEdges * 2);
      this.head = new Int32Array(nodes).fill(-1);
      this.level = new Int32Array(nodes);
      this.iter = new Int32Array(nodes);
    }
    /** Add capacity a→b of `cab` and b→a of `cba` (each is the other's reverse). */
    edge(a, b, cab, cba) {
      this.to[this.edges] = b;
      this.nxt[this.edges] = this.head[a];
      this.cap[this.edges] = cab;
      this.head[a] = this.edges++;
      this.to[this.edges] = a;
      this.nxt[this.edges] = this.head[b];
      this.cap[this.edges] = cba;
      this.head[b] = this.edges++;
    }
    bfs(s, t) {
      this.level.fill(-1);
      const q = new Int32Array(this.level.length);
      let qh = 0;
      let qt = 0;
      q[qt++] = s;
      this.level[s] = 0;
      while (qh < qt) {
        const v = q[qh++];
        for (let e = this.head[v]; e !== -1; e = this.nxt[e]) {
          if (this.cap[e] > 1e-9 && this.level[this.to[e]] < 0) {
            this.level[this.to[e]] = this.level[v] + 1;
            q[qt++] = this.to[e];
          }
        }
      }
      return this.level[t] >= 0;
    }
    dfs(v, t, f) {
      if (v === t) return f;
      for (; this.iter[v] !== -1; this.iter[v] = this.nxt[this.iter[v]]) {
        const e = this.iter[v];
        const u = this.to[e];
        if (this.cap[e] > 1e-9 && this.level[u] === this.level[v] + 1) {
          const d = this.dfs(u, t, Math.min(f, this.cap[e]));
          if (d > 0) {
            this.cap[e] -= d;
            this.cap[e ^ 1] += d;
            return d;
          }
        }
      }
      return 0;
    }
    run(s, t) {
      while (this.bfs(s, t)) {
        this.iter.set(this.head);
        for (; ; ) {
          const f = this.dfs(s, t, Infinity);
          if (f <= 0) break;
        }
      }
    }
    /** After run(): nodes still reachable from `s` in the residual graph. */
    sourceSide(s) {
      const seen = new Uint8Array(this.level.length);
      const q = new Int32Array(this.level.length);
      let qh = 0;
      let qt = 0;
      q[qt++] = s;
      seen[s] = 1;
      while (qh < qt) {
        const v = q[qh++];
        for (let e = this.head[v]; e !== -1; e = this.nxt[e]) {
          if (this.cap[e] > 1e-9 && !seen[this.to[e]]) {
            seen[this.to[e]] = 1;
            q[qt++] = this.to[e];
          }
        }
      }
      return seen;
    }
  };
  var INF = 1e15;
  var EPS_D = 0.4;
  var MASK_MAX = 3;
  var MASK_SCALE = 96;
  var MAX_NODES = 6e4;
  function cutOverlap(input) {
    const { w, h, contested, sSeed, tSeed } = input;
    let ds = 1;
    let contestedCount = 0;
    for (let p = 0; p < w * h; p++) if (contested[p]) contestedCount++;
    while (contestedCount / (ds * ds) > MAX_NODES) ds++;
    const dw = Math.ceil(w / ds);
    const dh = Math.ceil(h / ds);
    const dContested = new Uint8Array(dw * dh);
    const dS = new Uint8Array(dw * dh);
    const dT = new Uint8Array(dw * dh);
    const dDiff = new Float32Array(dw * dh);
    const dGrad = new Float32Array(dw * dh);
    const dN = new Float32Array(dw * dh);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        const dp = (y / ds | 0) * dw + (x / ds | 0);
        if (contested[p]) {
          dContested[dp] = 1;
          dDiff[dp] += input.diff[p];
          dGrad[dp] += input.grad[p];
          dN[dp]++;
        }
        if (sSeed[p]) dS[dp] = 1;
        if (tSeed[p]) dT[dp] = 1;
      }
    for (let dp = 0; dp < dw * dh; dp++)
      if (dN[dp] > 0) {
        dDiff[dp] /= dN[dp];
        dGrad[dp] /= dN[dp];
      }
    const id = new Int32Array(dw * dh).fill(-1);
    let nodes = 0;
    for (let dp = 0; dp < dw * dh; dp++) if (dContested[dp]) id[dp] = nodes++;
    const S = nodes;
    const T = nodes + 1;
    const flow = new MaxFlow(nodes + 2, nodes * 4 + nodes + 4);
    let haveS = false;
    let haveT = false;
    for (let y = 0; y < dh; y++)
      for (let x = 0; x < dw; x++) {
        const dp = y * dw + x;
        if (id[dp] < 0) continue;
        if (dS[dp]) {
          flow.edge(S, id[dp], INF, 0);
          haveS = true;
        } else if (dT[dp]) {
          flow.edge(id[dp], T, INF, 0);
          haveT = true;
        }
        for (const [nx, ny] of [
          [x + 1, y],
          [x, y + 1]
        ]) {
          if (nx >= dw || ny >= dh) continue;
          const nq = ny * dw + nx;
          if (id[nq] < 0) continue;
          const mask = 1 + Math.min(dGrad[dp] + dGrad[nq], (MASK_MAX - 1) * MASK_SCALE) / MASK_SCALE;
          const c = (dDiff[dp] + dDiff[nq] + EPS_D) / mask;
          flow.edge(id[dp], id[nq], c, c);
        }
      }
    const labels = new Uint8Array(w * h);
    if (!haveS || !haveT) {
      const toNew = !haveS;
      if (toNew) {
        for (let p = 0; p < w * h; p++) if (contested[p]) labels[p] = 1;
      }
      return labels;
    }
    flow.run(S, T);
    const src = flow.sourceSide(S);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        if (!contested[p]) continue;
        const dp = (y / ds | 0) * dw + (x / ds | 0);
        labels[p] = id[dp] >= 0 && !src[id[dp]] ? 1 : 0;
      }
    return labels;
  }

  // src/pano-rot.ts
  var M3_I = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  function m3Mul(a, b) {
    const o = new Array(9).fill(0);
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++)
        o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    return o;
  }
  function m3T(a) {
    return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
  }
  function m3V(a, v) {
    return [
      a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
      a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
      a[6] * v[0] + a[7] * v[1] + a[8] * v[2]
    ];
  }
  function expSO3(r) {
    const th = Math.hypot(r[0], r[1], r[2]);
    if (th < 1e-12) return [...M3_I];
    const kx = r[0] / th;
    const ky = r[1] / th;
    const kz = r[2] / th;
    const c = Math.cos(th);
    const s = Math.sin(th);
    const t = 1 - c;
    return [
      t * kx * kx + c,
      t * kx * ky - s * kz,
      t * kx * kz + s * ky,
      t * kx * ky + s * kz,
      t * ky * ky + c,
      t * ky * kz - s * kx,
      t * kx * kz - s * ky,
      t * ky * kz + s * kx,
      t * kz * kz + c
    ];
  }
  function logSO3(R) {
    const tr = R[0] + R[4] + R[8];
    const cos = Math.min(1, Math.max(-1, (tr - 1) / 2));
    const th = Math.acos(cos);
    if (th < 1e-9) return [0, 0, 0];
    const s = 2 * Math.sin(th);
    return [
      (R[7] - R[5]) / s * th,
      (R[2] - R[6]) / s * th,
      (R[3] - R[1]) / s * th
    ];
  }
  function so3Orthonormalize(M) {
    let r0 = [M[0], M[1], M[2]];
    const n0 = Math.hypot(...r0) || 1;
    r0 = [r0[0] / n0, r0[1] / n0, r0[2] / n0];
    let r1 = [M[3], M[4], M[5]];
    const d01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
    r1 = [r1[0] - d01 * r0[0], r1[1] - d01 * r0[1], r1[2] - d01 * r0[2]];
    const n1 = Math.hypot(...r1) || 1;
    r1 = [r1[0] / n1, r1[1] / n1, r1[2] / n1];
    const r2 = [
      r0[1] * r1[2] - r0[2] * r1[1],
      r0[2] * r1[0] - r0[0] * r1[2],
      r0[0] * r1[1] - r0[1] * r1[0]
    ];
    return [...r0, ...r1, ...r2];
  }
  function rotationFromHomography(Hc, f) {
    const M = [
      Hc[0],
      Hc[1],
      Hc[2] / f,
      Hc[3],
      Hc[4],
      Hc[5] / f,
      Hc[6] * f,
      Hc[7] * f,
      Hc[8]
    ];
    const det = M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
    const s = det > 1e-12 ? Math.pow(det, -1 / 3) : 1;
    return so3Orthonormalize(M.map((v) => v * s));
  }
  function distortNorm(xu, yu, k1, k2) {
    const r2 = xu * xu + yu * yu;
    const d = 1 + k1 * r2 + k2 * r2 * r2;
    return { x: xu * d, y: yu * d };
  }
  function undistortNorm(xd, yd, k1, k2) {
    let xu = xd;
    let yu = yd;
    for (let i = 0; i < 10; i++) {
      const r2 = xu * xu + yu * yu;
      const d = 1 + k1 * r2 + k2 * r2 * r2;
      if (d < 0.2) break;
      xu = xd / d;
      yu = yd / d;
    }
    return { x: xu, y: yu };
  }
  var MIN_LENS_SLOPE = 0.25;
  function radiusAtSlope(k1, k2, slope) {
    const a = 5 * k2;
    const b = 3 * k1;
    const c = 1 - slope;
    let s = Infinity;
    if (Math.abs(a) < 1e-12) {
      if (b < 0) s = -c / b;
    } else {
      const disc = b * b - 4 * a * c;
      if (disc >= 0) {
        const q = Math.sqrt(disc);
        for (const root of [(-b - q) / (2 * a), (-b + q) / (2 * a)]) if (root > 0 && root < s) s = root;
      }
    }
    return Math.sqrt(s);
  }
  function lensFoldRadius(k1, k2) {
    return radiusAtSlope(k1, k2, 0);
  }
  function lensShortfall(k1, k2, rd) {
    const r = radiusAtSlope(k1, k2, MIN_LENS_SLOPE);
    if (!isFinite(r)) return 0;
    return Math.max(0, rd - r * (1 + k1 * r * r + k2 * r ** 4));
  }
  var HUBER_PX = 4;
  var LENS_REACH_WIDTH = 0.01;
  var K_MAX = 0.8;
  function solveDamped(A, b, m, lambda) {
    const L = new Float64Array(m * m);
    for (let r = 0; r < m; r++)
      for (let c = 0; c <= r; c++) {
        let sum = A[r * m + c] + (r === c ? lambda * Math.max(A[r * m + r], 1e-9) : 0);
        for (let k = 0; k < c; k++) sum -= L[r * m + k] * L[c * m + k];
        if (r === c) {
          if (sum <= 0) return null;
          L[r * m + r] = Math.sqrt(sum);
        } else {
          L[r * m + c] = sum / L[c * m + c];
        }
      }
    const y = new Float64Array(m);
    for (let r = 0; r < m; r++) {
      let sum = b[r];
      for (let k = 0; k < r; k++) sum -= L[r * m + k] * y[k];
      y[r] = sum / L[r * m + r];
    }
    const x = new Float64Array(m);
    for (let r = m - 1; r >= 0; r--) {
      let sum = y[r];
      for (let k = r + 1; k < m; k++) sum -= L[k * m + r] * x[k];
      x[r] = sum / L[r * m + r];
    }
    return x;
  }
  function bundleAdjust(pairs, rInit, fInit, priors) {
    const n = rInit.length;
    const m = 3 + 3 * (n - 1);
    const nData = pairs.reduce((s, p2) => s + p2.pts.length, 0) * 2;
    const nRes = nData + (priors ? 3 : 0) + (priors?.frameRadius ? 1 : 0);
    const priorWeight = (width) => Math.sqrt(nData) / width;
    const p0 = new Float64Array(m);
    p0[0] = fInit;
    for (let i = 1; i < n; i++) p0.set(logSO3(rInit[i]), 3 + 3 * (i - 1));
    const rotsOf = (p2) => {
      const R = [[...M3_I]];
      for (let i = 1; i < n; i++) {
        const o = 3 + 3 * (i - 1);
        R.push(expSO3([p2[o], p2[o + 1], p2[o + 2]]));
      }
      return R;
    };
    const residuals = (p2, out) => {
      const f = p2[0];
      const k1 = p2[1];
      const k2 = p2[2];
      const R = rotsOf(p2);
      const RT = R.map(m3T);
      let k = 0;
      for (const pair of pairs) {
        const Rji = m3Mul(RT[pair.i], R[pair.j]);
        for (const pt of pair.pts) {
          const u = undistortNorm(pt.xj / f, pt.yj / f, k1, k2);
          const ray = [u.x, u.y, 1];
          const c = m3V(Rji, ray);
          if (c[2] < 1e-6) {
            out[k++] = 1e3;
            out[k++] = 1e3;
            continue;
          }
          const d = distortNorm(c[0] / c[2], c[1] / c[2], k1, k2);
          let ex = f * d.x - pt.xi;
          let ey = f * d.y - pt.yi;
          const e = Math.hypot(ex, ey);
          if (e > HUBER_PX) {
            const w = Math.sqrt(HUBER_PX / e);
            ex *= w;
            ey *= w;
          }
          out[k++] = ex;
          out[k++] = ey;
        }
      }
      if (priors) {
        out[k++] = priorWeight(priors.focal) * Math.log(f / fInit);
        out[k++] = priorWeight(priors.k1) * k1;
        out[k++] = priorWeight(priors.k2) * k2;
        if (priors.frameRadius)
          out[k++] = priorWeight(LENS_REACH_WIDTH) * lensShortfall(k1, k2, priors.frameRadius / f);
      }
    };
    const r = new Float64Array(nRes);
    const rTmp = new Float64Array(nRes);
    const J = new Float64Array(nRes * m);
    let p = Float64Array.from(p0);
    residuals(p, r);
    let cost = r.reduce((s, v) => s + v * v, 0);
    const lmRun = (nFrozen, maxIter) => {
      let lambda = 1e-3;
      let smallSteps = 0;
      const frozen = (c) => c >= 1 && c <= nFrozen;
      for (let iter = 0; iter < maxIter; iter++) {
        for (let c = 0; c < m; c++) {
          if (frozen(c)) {
            for (let row = 0; row < nRes; row++) J[row * m + c] = 0;
            continue;
          }
          const eps = c === 0 ? Math.max(1e-3 * p[0], 0.05) : c <= 2 ? 1e-4 : 1e-5;
          const save = p[c];
          p[c] = save + eps;
          residuals(p, rTmp);
          for (let row = 0; row < nRes; row++) J[row * m + c] = rTmp[row];
          p[c] = save - eps;
          residuals(p, rTmp);
          for (let row = 0; row < nRes; row++)
            J[row * m + c] = (J[row * m + c] - rTmp[row]) / (2 * eps);
          p[c] = save;
        }
        const A = new Float64Array(m * m);
        const g = new Float64Array(m);
        for (let row = 0; row < nRes; row++) {
          const ro = row * m;
          for (let a = 0; a < m; a++) {
            const Ja = J[ro + a];
            if (Ja === 0) continue;
            g[a] -= Ja * r[row];
            for (let b = a; b < m; b++) A[a * m + b] += Ja * J[ro + b];
          }
        }
        for (let a = 0; a < m; a++) for (let b = 0; b < a; b++) A[a * m + b] = A[b * m + a];
        for (let c = 1; c <= nFrozen; c++) A[c * m + c] = 1;
        let improved = false;
        while (lambda <= 1e8) {
          const delta = solveDamped(A, g, m, lambda);
          if (delta) {
            const cand = Float64Array.from(p);
            for (let c = 0; c < m; c++) cand[c] += frozen(c) ? 0 : delta[c];
            if (cand[0] > 0.1 * fInit && cand[0] < 10 * fInit && Math.abs(cand[1]) < K_MAX && Math.abs(cand[2]) < K_MAX) {
              residuals(cand, rTmp);
              const cCost = rTmp.reduce((s, v) => s + v * v, 0);
              if (isFinite(cCost) && cCost < cost) {
                p = cand;
                r.set(rTmp);
                const rel = (cost - cCost) / Math.max(cost, 1e-12);
                cost = cCost;
                lambda = Math.max(lambda / 3, 1e-8);
                improved = true;
                smallSteps = rel < 1e-7 ? smallSteps + 1 : 0;
                if (smallSteps >= 4) iter = maxIter;
                break;
              }
            }
          }
          lambda *= 10;
        }
        if (!improved) break;
      }
    };
    lmRun(2, 60);
    lmRun(1, 40);
    lmRun(0, 60);
    let dataCost = 0;
    for (let k = 0; k < nData; k++) dataCost += r[k] * r[k];
    return {
      R: rotsOf(p),
      f: p[0],
      k1: p[1],
      k2: p[2],
      rmse: Math.sqrt(dataCost / Math.max(1, nData))
    };
  }
  function symmetricEigen(A) {
    const a = [...A];
    let V = [...M3_I];
    for (let sweep = 0; sweep < 24; sweep++) {
      let p = 0;
      let q = 1;
      let mx = Math.abs(a[1]);
      if (Math.abs(a[2]) > mx) {
        mx = Math.abs(a[2]);
        p = 0;
        q = 2;
      }
      if (Math.abs(a[5]) > mx) {
        mx = Math.abs(a[5]);
        p = 1;
        q = 2;
      }
      if (mx < 1e-12) break;
      const app = a[p * 3 + p];
      const aqq = a[q * 3 + q];
      const apq = a[p * 3 + q];
      const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
      const c = Math.cos(phi);
      const s = Math.sin(phi);
      const G = [...M3_I];
      G[p * 3 + p] = c;
      G[q * 3 + q] = c;
      G[p * 3 + q] = s;
      G[q * 3 + p] = -s;
      const GT = m3T(G);
      const next = m3Mul(GT, m3Mul(a, G));
      a.splice(0, 9, ...next);
      V = m3Mul(V, G);
    }
    const order = [0, 1, 2].sort((i, j) => a[i * 4] - a[j * 4]);
    return {
      values: order.map((i) => a[i * 4]),
      vectors: order.map((i) => [V[i], V[3 + i], V[6 + i]])
    };
  }
  function rotationBetween(from, to) {
    const cross = [
      from[1] * to[2] - from[2] * to[1],
      from[2] * to[0] - from[0] * to[2],
      from[0] * to[1] - from[1] * to[0]
    ];
    const s = Math.hypot(...cross);
    const c = Math.min(1, Math.max(-1, from[0] * to[0] + from[1] * to[1] + from[2] * to[2]));
    if (s < 1e-12) return c > 0 ? [...M3_I] : expSO3([Math.PI, 0, 0]);
    const angle = Math.atan2(s, c);
    return expSO3([cross[0] / s * angle, cross[1] / s * angle, cross[2] / s * angle]);
  }
  var MIN_SWEEP = 3 * Math.PI / 180;
  var MIN_SWEEP_SPREAD = MIN_SWEEP * MIN_SWEEP / 12;
  var SWEEP_OVER_JITTER = 4;
  function waveCorrect(Rs) {
    const A = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const R of Rs) {
      const x = [R[0], R[3], R[6]];
      for (let r = 0; r < 3; r++)
        for (let c = 0; c < 3; c++) A[r * 3 + c] += x[r] * x[c];
    }
    const { values, vectors } = symmetricEigen(A);
    const swept = values[1] >= MIN_SWEEP_SPREAD * Rs.length && values[1] >= SWEEP_OVER_JITTER * values[0];
    let up = swept ? vectors[0] : levelledUp(vectors[2]);
    let ySum = 0;
    for (const R of Rs) ySum += R[1] * up[0] + R[4] * up[1] + R[7] * up[2];
    if (ySum < 0) up = [-up[0], -up[1], -up[2]];
    const W = rotationBetween(up, [0, 1, 0]);
    return Rs.map((R) => so3Orthonormalize(m3Mul(W, R)));
  }
  function levelledUp(xAxis) {
    const up = [-xAxis[1] * xAxis[0], 1 - xAxis[1] * xAxis[1], -xAxis[1] * xAxis[2]];
    const len = Math.hypot(...up);
    return [up[0] / len, up[1] / len, up[2] / len];
  }
  function yawOf(R) {
    return Math.atan2(R[2], R[8]);
  }
  function centerYaw(Rs, center) {
    const y = yawOf(Rs[center]);
    const W = expSO3([0, -y, 0]);
    return Rs.map((R) => m3Mul(W, R));
  }
  function sweepAcross(Rs) {
    const across = Rs.map((R) => Math.atan2(R[2], R[8]));
    const upDown = Rs.map((R) => Math.asin(Math.max(-1, Math.min(1, R[5]))));
    const spread = (a) => Math.max(...a) - Math.min(...a);
    if (spread(upDown) <= spread(across)) return { Rs, quarterTurn: false };
    const W = expSO3([0, 0, -Math.PI / 2]);
    return { Rs: Rs.map((R) => m3Mul(W, R)), quarterTurn: true };
  }

  // src/pano-cyl.ts
  function mul3(a, b) {
    const o = new Array(9).fill(0);
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++)
        o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    return o;
  }
  function centerHomography(h, aW, aH, bW, bH) {
    const toCenterA = [1, 0, -aW / 2, 0, 1, -aH / 2, 0, 0, 1];
    const fromCenterB = [1, 0, bW / 2, 0, 1, bH / 2, 0, 0, 1];
    return mul3(toCenterA, mul3(h, fromCenterB));
  }
  function focalsFromHomography(hIn) {
    const h = hIn.map((v) => v / hIn[8]);
    const out = {};
    let d1 = h[6] * h[7];
    let d2 = (h[7] - h[6]) * (h[7] + h[6]);
    let v1 = -(h[0] * h[1] + h[3] * h[4]) / d1;
    let v2 = (h[0] * h[0] + h[3] * h[3] - h[1] * h[1] - h[4] * h[4]) / d2;
    if (v1 < v2) [v1, v2] = [v2, v1];
    if (v1 > 0 && v2 > 0) out.f1 = Math.sqrt(Math.abs(d1) > Math.abs(d2) ? v1 : v2);
    else if (v1 > 0) out.f1 = Math.sqrt(v1);
    d1 = h[0] * h[3] + h[1] * h[4];
    d2 = h[0] * h[0] + h[1] * h[1] - h[3] * h[3] - h[4] * h[4];
    v1 = -h[2] * h[5] / d1;
    v2 = (h[5] * h[5] - h[2] * h[2]) / d2;
    if (v1 < v2) [v1, v2] = [v2, v1];
    if (v1 > 0 && v2 > 0) out.f0 = Math.sqrt(Math.abs(d1) > Math.abs(d2) ? v1 : v2);
    else if (v1 > 0) out.f0 = Math.sqrt(v1);
    return out;
  }
  function estimateFocalFromHomographies(centeredHoms) {
    const est = [];
    for (const h of centeredHoms) {
      const { f0, f1 } = focalsFromHomography(h);
      if (f0 && f1 && isFinite(f0) && isFinite(f1)) est.push(Math.sqrt(f0 * f1));
      else if (f0 && isFinite(f0)) est.push(f0);
      else if (f1 && isFinite(f1)) est.push(f1);
    }
    if (!est.length) return 0;
    est.sort((a, b) => a - b);
    return est[est.length >> 1];
  }
  function matchPairs(cv, aGray, bGray, nfeatures) {
    const fa = detectFeatures(cv, aGray, nfeatures);
    const fb = detectFeatures(cv, bGray, nfeatures);
    try {
      const matches = matchFeatures(cv, fb.desc, fa.desc, 0.75);
      if (matches.length < 12) return null;
      const all = matches.map((m) => {
        const a = fa.kp.get(m.ti).pt;
        const b = fb.kp.get(m.qi).pt;
        return { ax: a.x, ay: a.y, bx: b.x, by: b.y };
      });
      const src = new cv.Mat(all.length, 1, cv.CV_32FC2);
      const dst = new cv.Mat(all.length, 1, cv.CV_32FC2);
      for (let i = 0; i < all.length; i++) {
        src.data32F[i * 2] = all[i].bx;
        src.data32F[i * 2 + 1] = all[i].by;
        dst.data32F[i * 2] = all[i].ax;
        dst.data32F[i * 2 + 1] = all[i].ay;
      }
      const mask = new cv.Mat();
      const M = cv.findHomography(src, dst, cv.RANSAC, 4, mask);
      let out = null;
      if (M && !M.empty()) {
        const pts = [];
        for (let i = 0; i < mask.rows; i++) if (mask.data[i]) pts.push(all[i]);
        if (pts.length >= 12)
          out = { pts, H: Array.from(M.data64F), inliers: pts.length };
      }
      freeAll(M, mask, src, dst);
      if (!out) out = { pts: all, inliers: all.length };
      return out;
    } finally {
      freeFeatures(fa);
      freeFeatures(fb);
    }
  }
  var STRIP_BYTES_PER_PX = 128;
  var STRIP_LEVELS_MAX = 6;
  var STRIP_LEVELS_MIN = 3;
  function planStrips(canvasW, canvasH, budgetBytes) {
    const usable = budgetBytes * 0.6;
    for (let levels = STRIP_LEVELS_MAX; levels >= STRIP_LEVELS_MIN; levels--) {
      const margin = 1 << levels;
      const minPadded = 3 * margin;
      if (canvasW * minPadded * STRIP_BYTES_PER_PX > usable) continue;
      const maxRows = Math.floor(usable / (canvasW * STRIP_BYTES_PER_PX)) - 2 * margin;
      const rows = clamp(maxRows, margin, canvasH);
      const strips = [];
      for (let y = 0; y < canvasH; y += rows) strips.push({ y, h: Math.min(rows, canvasH - y) });
      return { strips, levels, margin };
    }
    return null;
  }
  function estimateExposureGamma(cv, lowWarps, lowCovs, exifExposure) {
    const n = lowWarps.length;
    const w = lowCovs[0].cols;
    const h = lowCovs[0].rows;
    const lumas = lowWarps.map((m) => {
      const g = new cv.Mat();
      cv.cvtColor(m, g, cv.COLOR_RGB2GRAY);
      const d = new Uint8Array(g.data);
      g.delete();
      return d;
    });
    const covs = lowCovs.map((c) => new Uint8Array(c.data));
    const mult = [1];
    for (let i = 0; i < n - 1; i++) {
      const ratios = [];
      for (let p = 0; p < w * h; p++) {
        if (covs[i][p] <= 128 || covs[i + 1][p] <= 128) continue;
        const a = lumas[i][p];
        const b = lumas[i + 1][p];
        if (a < 8 || a > 247 || b < 8 || b > 247) continue;
        ratios.push(a / b);
      }
      let m;
      if (ratios.length >= 64) {
        ratios.sort((x, y) => x - y);
        m = ratios[ratios.length >> 1];
      } else if (exifExposure[i] && exifExposure[i + 1]) {
        m = Math.pow(exifExposure[i] / exifExposure[i + 1], 1 / EXPOSURE_GAMMA);
      } else {
        m = 1;
      }
      mult.push(mult[i] * m);
    }
    const sorted = [...mult].sort((a, b) => a - b);
    const anchor = sorted[sorted.length >> 1] || 1;
    return mult.map((m) => clamp(m / anchor, 0.22, 4.5));
  }
  function dilateMax(a, w, h, r) {
    const tmp = new Float32Array(a.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let m = 0;
        for (let d = -r; d <= r; d++) {
          const xx = x + d;
          if (xx >= 0 && xx < w) m = Math.max(m, a[y * w + xx]);
        }
        tmp[y * w + x] = m;
      }
    for (let x = 0; x < w; x++)
      for (let y = 0; y < h; y++) {
        let m = 0;
        for (let d = -r; d <= r; d++) {
          const yy = y + d;
          if (yy >= 0 && yy < h) m = Math.max(m, tmp[yy * w + x]);
        }
        a[y * w + x] = m;
      }
  }
  var DISAGREEMENT_SIGMA = 2;
  function seamMasks(cv, lowWarps, lowCovs) {
    const n = lowWarps.length;
    const w = lowCovs[0].cols;
    const h = lowCovs[0].rows;
    const owner = new Int16Array(w * h).fill(-1);
    const grayData = [];
    const softData = [];
    for (const m of lowWarps) {
      const g = new cv.Mat();
      cv.cvtColor(m, g, cv.COLOR_RGB2GRAY);
      grayData.push(new Uint8Array(g.data));
      cv.GaussianBlur(g, g, new cv.Size(0, 0), DISAGREEMENT_SIGMA);
      softData.push(new Uint8Array(g.data));
      g.delete();
    }
    const covData = lowCovs.map((c) => new Uint8Array(c.data));
    const gradOf = (g) => {
      const out = new Float32Array(w * h);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const p = y * w + x;
          const dx = Math.abs(g[y * w + Math.min(w - 1, x + 1)] - g[y * w + Math.max(0, x - 1)]);
          const dy = Math.abs(g[Math.min(h - 1, y + 1) * w + x] - g[Math.max(0, y - 1) * w + x]);
          out[p] = dx + dy;
        }
      return out;
    };
    const grads = grayData.map(gradOf);
    const mosaicGray = new Uint8Array(w * h);
    const mosaicGrad = new Float32Array(w * h);
    for (let i = 0; i < n; i++) {
      if (i === 0) {
        for (let p = 0; p < w * h; p++)
          if (covData[0][p] > 128) {
            owner[p] = 0;
            mosaicGray[p] = softData[0][p];
            mosaicGrad[p] = grads[0][p];
          }
        continue;
      }
      let x0 = w;
      let x1 = -1;
      let y0 = h;
      let y1 = -1;
      let any = false;
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const p = y * w + x;
          if (covData[i][p] > 128 && owner[p] >= 0) {
            any = true;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
          }
        }
      if (!any) {
        for (let p = 0; p < w * h; p++)
          if (covData[i][p] > 128 && owner[p] === -1) {
            owner[p] = i;
            mosaicGray[p] = softData[i][p];
            mosaicGrad[p] = grads[i][p];
          }
        continue;
      }
      const bw = x1 - x0 + 1;
      const bh = y1 - y0 + 1;
      const contested = new Uint8Array(bw * bh);
      const sSeed = new Uint8Array(bw * bh);
      const tSeed = new Uint8Array(bw * bh);
      const diff = new Float32Array(bw * bh);
      const grad = new Float32Array(bw * bh);
      for (let y = 0; y < bh; y++)
        for (let x = 0; x < bw; x++) {
          const p = (y0 + y) * w + (x0 + x);
          const b = y * bw + x;
          const inNew = covData[i][p] > 128;
          const inMosaic = owner[p] >= 0;
          if (!(inNew && inMosaic)) continue;
          contested[b] = 1;
          diff[b] = Math.abs(mosaicGray[p] - softData[i][p]);
          grad[b] = 0.5 * (mosaicGrad[p] + grads[i][p]);
          for (const [nx, ny] of [
            [x0 + x - 1, y0 + y],
            [x0 + x + 1, y0 + y],
            [x0 + x, y0 + y - 1],
            [x0 + x, y0 + y + 1]
          ]) {
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            const q = ny * w + nx;
            const qNew = covData[i][q] > 128;
            const qMosaic = owner[q] >= 0;
            if (qMosaic && !qNew) sSeed[b] = 1;
            if (qNew && !qMosaic) tSeed[b] = 1;
          }
        }
      dilateMax(diff, bw, bh, 6);
      const labels = cutOverlap({ w: bw, h: bh, contested, sSeed, tSeed, diff, grad });
      for (let y = 0; y < bh; y++)
        for (let x = 0; x < bw; x++) {
          const p = (y0 + y) * w + (x0 + x);
          if (labels[y * bw + x]) {
            owner[p] = i;
            mosaicGray[p] = softData[i][p];
            mosaicGrad[p] = grads[i][p];
          }
        }
      for (let p = 0; p < w * h; p++)
        if (covData[i][p] > 128 && owner[p] === -1) {
          owner[p] = i;
          mosaicGray[p] = softData[i][p];
          mosaicGrad[p] = grads[i][p];
        }
    }
    const masks = [];
    const sum = new cv.Mat(h, w, cv.CV_32FC1, new cv.Scalar(1e-4));
    for (let i = 0; i < n; i++) {
      const m = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
      const md = m.data;
      for (let p = 0; p < w * h; p++) if (owner[p] === i) md[p] = 255;
      const soft = new cv.Mat();
      cv.GaussianBlur(m, soft, new cv.Size(5, 5), 0);
      m.delete();
      const f = new cv.Mat();
      soft.convertTo(f, cv.CV_32FC1, 1 / 255);
      soft.delete();
      masks.push(f);
    }
    confineToCoverage(cv, masks, lowCovs, sum);
    sum.delete();
    return masks;
  }
  function confineToCoverage(cv, masks, covs, sum) {
    for (let i = 0; i < masks.length; i++) {
      const inside = new cv.Mat();
      cv.threshold(covs[i], inside, 128, 1, cv.THRESH_BINARY);
      const inside32 = new cv.Mat();
      inside.convertTo(inside32, cv.CV_32FC1);
      cv.multiply(masks[i], inside32, masks[i]);
      cv.add(sum, masks[i], sum);
      freeAll(inside, inside32);
    }
    for (const m of masks) cv.divide(m, sum, m);
  }
  function overlapMismatch(pixels, coverage, w, h) {
    const out = [];
    for (let i = 0; i + 1 < pixels.length; i++) {
      const sums = [0, 0];
      const counts = [0, 0];
      for (let p = 0; p < w * h; p++) {
        if (coverage[i][p] <= 128 || coverage[i + 1][p] <= 128) continue;
        const half = p / w < h / 2 ? 0 : 1;
        for (let ch = 0; ch < 3; ch++) sums[half] += Math.abs(pixels[i][p * 3 + ch] - pixels[i + 1][p * 3 + ch]);
        counts[half] += 3;
      }
      out.push(sums.map((s, k) => s / Math.max(1, counts[k])));
    }
    return out;
  }
  var SMALL_EDGE = 1200;
  var AGREE_SPREAD = 8;
  var DISAGREE_SPREAD = 24;
  function blurRenormMasks(cv, masks, covs, lowWarps) {
    const rows = masks[0].rows;
    const cols = masks[0].cols;
    const k = Math.max(9, Math.round(Math.min(rows, cols) / 4) * 2 + 1);
    const out = masks.map((m) => {
      const b = new cv.Mat();
      cv.GaussianBlur(m, b, new cv.Size(k, k), 0);
      return b;
    });
    const gate = disagreementGate(cv, lowWarps, covs);
    for (let i = 0; i < out.length; i++) {
      const wide = out[i].data32F;
      const own = masks[i].data32F;
      for (let p = 0; p < gate.length; p++) wide[p] += gate[p] * (own[p] - wide[p]);
    }
    const sum = new cv.Mat(rows, cols, cv.CV_32FC1, new cv.Scalar(1e-4));
    confineToCoverage(cv, out, covs, sum);
    sum.delete();
    return out;
  }
  function disagreementGate(cv, lowWarps, covs) {
    const rows = covs[0].rows;
    const cols = covs[0].cols;
    const greys = lowWarps.map((m2) => {
      const g = new cv.Mat();
      cv.cvtColor(m2, g, cv.COLOR_RGB2GRAY);
      cv.GaussianBlur(g, g, new cv.Size(3, 3), 0);
      const d = new Uint8Array(g.data);
      g.delete();
      return d;
    });
    const covData = covs.map((c) => new Uint8Array(c.data));
    const gate = new Float32Array(rows * cols);
    for (let p = 0; p < gate.length; p++) {
      let lo = 255;
      let hi = 0;
      for (let i = 0; i < greys.length; i++) {
        if (covData[i][p] <= 128) continue;
        lo = Math.min(lo, greys[i][p]);
        hi = Math.max(hi, greys[i][p]);
      }
      gate[p] = clamp((hi - lo - AGREE_SPREAD) / (DISAGREE_SPREAD - AGREE_SPREAD), 0, 1);
    }
    dilateMax(gate, cols, rows, 3);
    const m = cv.matFromArray(rows, cols, cv.CV_32FC1, gate);
    cv.GaussianBlur(m, m, new cv.Size(5, 5), 0);
    const soft = Float32Array.from(m.data32F);
    m.delete();
    for (let p = 0; p < soft.length; p++) if (gate[p] >= 1) soft[p] = 1;
    return soft;
  }
  function coverageWeight(cv, cov) {
    const bin = new cv.Mat();
    cv.threshold(cov, bin, 128, 255, cv.THRESH_BINARY);
    const weight = new cv.Mat();
    cv.distanceTransform(bin, weight, cv.DIST_L2, 3);
    bin.delete();
    return weight;
  }
  async function stitchCylindrical(cv, sources, opts) {
    const n = sources.length;
    if (n < 2) throw new Error(say("Panorama stitching needs at least 2 photos."));
    const progress = opts.onProgress ?? (() => {
    });
    progress(0.16, say("Matching frames\u2026"));
    const smalls = [];
    for (const s of sources) smalls.push(await s.decodeSmall(SMALL_EDGE));
    const smallScale = smalls[0].cols / sources[0].width;
    const grays = smalls.map((s) => {
      const gray = toGray(cv, s);
      const norm = normalizeForFeatures(cv, gray);
      gray.delete();
      return norm;
    });
    const adjacent = [];
    try {
      for (let i = 0; i < n - 1; i++) {
        const mp = matchPairs(cv, grays[i], grays[i + 1], opts.nfeatures);
        if (!mp || mp.inliers < 12)
          throw new Error(
            say(
              "Couldn't find enough overlap between image {first} and {second}. Ensure the photos overlap by ~30% and are a single left-to-right row. Raising Feature matching may help low-texture scenes.",
              { first: i + 1, second: i + 2 }
            )
          );
        adjacent.push(mp);
        progress(0.16 + 0.06 * ((i + 1) / (n - 1)), say("Matching {done}/{total}", { done: i + 1, total: n - 1 }));
        await tick();
      }
    } finally {
      if (adjacent.length < n - 1) freeAll(...grays);
    }
    const extras = [];
    for (let i = 0; i + 2 < n; i++) {
      const mp = matchPairs(cv, grays[i], grays[i + 2], opts.nfeatures);
      if (mp && mp.H && mp.inliers >= 30) extras.push({ i, j: i + 2, mp });
      await tick();
    }
    freeAll(...grays);
    let fSmall = 0;
    const exifF = sources.map((s, i) => s.focal35 && s.focal35 > 0 ? s.focal35 / 36 * Math.max(smalls[i].cols, smalls[i].rows) : 0).filter((v) => v > 0);
    if (exifF.length) {
      exifF.sort((a, b) => a - b);
      fSmall = exifF[exifF.length >> 1];
    }
    const centeredHs = adjacent.map(
      (mp, i) => mp.H ? centerHomography(mp.H, smalls[i].cols, smalls[i].rows, smalls[i + 1].cols, smalls[i + 1].rows) : null
    );
    if (!fSmall) {
      const est = estimateFocalFromHomographies(centeredHs.filter((h) => !!h));
      if (est > 0) fSmall = est;
    }
    if (!fSmall) fSmall = 0.9 * smalls[0].cols;
    const rInit = [expSO3([0, 0, 0])];
    for (let i = 0; i < n - 1; i++) {
      let rel;
      const Hc = centeredHs[i];
      if (Hc) {
        rel = rotationFromHomography(Hc, fSmall);
      } else {
        let dx = 0;
        let dy = 0;
        for (const p of adjacent[i].pts) {
          dx += p.ax - p.bx;
          dy += p.ay - p.by;
        }
        dx /= adjacent[i].pts.length;
        dy /= adjacent[i].pts.length;
        rel = expSO3([-dy / fSmall, dx / fSmall, 0]);
      }
      rInit.push(m3Mul(rInit[i], rel));
    }
    progress(0.26, say("Refining alignment\u2026"));
    await tick();
    const capPts = (arr, max) => {
      if (arr.length <= max) return arr;
      const step = arr.length / max;
      const out = [];
      for (let k = 0; k < max; k++) out.push(arr[Math.floor(k * step)]);
      return out;
    };
    const centerPts = (pts, ai, bi) => pts.map((p) => ({
      xi: p.ax - smalls[ai].cols / 2,
      yi: p.ay - smalls[ai].rows / 2,
      xj: p.bx - smalls[bi].cols / 2,
      yj: p.by - smalls[bi].rows / 2
    }));
    const baPairs = adjacent.map((mp, i) => ({
      i,
      j: i + 1,
      pts: centerPts(capPts(mp.pts, 250), i, i + 1)
    }));
    for (const e of extras)
      baPairs.push({ i: e.i, j: e.j, pts: centerPts(capPts(e.mp.pts, 150), e.i, e.j) });
    const ba = bundleAdjust(baPairs, rInit, fSmall, {
      focal: exifF.length ? 0.05 : 0.15,
      k1: 1,
      k2: 0.05,
      frameRadius: Math.max(...smalls.map((s) => Math.hypot(s.cols / 2, s.rows / 2)))
    });
    opts.onDebug?.("geometry", {
      inliers: adjacent.map((mp) => mp.inliers),
      focalSmall: ba.f,
      focalInit: fSmall,
      k1: ba.k1,
      k2: ba.k2,
      rmse: ba.rmse
    });
    const focalWork = ba.f / smallScale;
    const k1 = ba.k1;
    const k2 = ba.k2;
    let Rs = ba.R;
    if (ba.rmse > 25) progress(0.3, say("Alignment is approximate \u2014 expect soft overlaps"));
    if (opts.straighten) Rs = waveCorrect(Rs);
    const turned = sweepAcross(Rs);
    Rs = turned.Rs;
    const mid = n >> 1;
    Rs = centerYaw(Rs, mid);
    const RTs = Rs.map(m3T);
    const wrapPi = (a) => {
      const t = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
      return t - Math.PI;
    };
    const yaws = new Array(n);
    yaws[mid] = wrapPi(yawOf(Rs[mid]));
    for (let i = mid + 1; i < n; i++) yaws[i] = yaws[i - 1] + wrapPi(yawOf(Rs[i]) - yaws[i - 1]);
    for (let i = mid - 1; i >= 0; i--) yaws[i] = yaws[i + 1] + wrapPi(yawOf(Rs[i]) - yaws[i + 1]);
    const EDGE_SAMPLES = 32;
    const spans = sources.map((s, i) => {
      const w = s.width;
      const h = s.height;
      const span = {
        minU: Infinity,
        maxU: -Infinity,
        minV: Infinity,
        maxV: -Infinity,
        topV: -Infinity,
        bottomV: Infinity
      };
      const sample = (x, y) => {
        const und = undistortNorm((x - w / 2) / focalWork, (y - h / 2) / focalWork, k1, k2);
        const ray = [und.x, und.y, 1];
        const d = m3V(Rs[i], ray);
        const th = yaws[i] + wrapPi(Math.atan2(d[0], d[2]) - yaws[i]);
        const u = focalWork * th;
        const v = focalWork * d[1] / Math.hypot(d[0], d[2]);
        span.minU = Math.min(span.minU, u);
        span.maxU = Math.max(span.maxU, u);
        span.minV = Math.min(span.minV, v);
        span.maxV = Math.max(span.maxV, v);
        return v;
      };
      const edges = [[], [], [], []];
      for (let k = 0; k <= EDGE_SAMPLES; k++) {
        const x = k / EDGE_SAMPLES * w;
        const y = k / EDGE_SAMPLES * h;
        edges[0].push(sample(x, 0));
        edges[1].push(sample(x, h));
        edges[2].push(sample(0, y));
        edges[3].push(sample(w, y));
      }
      const mean = (a) => a.reduce((s2, v) => s2 + v, 0) / a.length;
      const byHeight = [...edges].sort((a, b) => mean(a) - mean(b));
      span.topV = Math.max(...byHeight[0]);
      span.bottomV = Math.min(...byHeight[3]);
      return span;
    });
    const uOrigin0 = Math.min(...spans.map((s) => s.minU));
    const maxU = Math.max(...spans.map((s) => s.maxU));
    const vOrigin = Math.min(...spans.map((s) => s.minV));
    const maxV = Math.max(...spans.map((s) => s.maxV));
    const top = Math.max(0, Math.ceil(Math.max(...spans.map((s) => s.topV)) - vOrigin));
    const bottom = Math.floor(Math.min(...spans.map((s) => s.bottomV)) - vOrigin);
    const canvasW0 = Math.ceil(maxU - uOrigin0);
    const canvasH = bottom - top;
    if (canvasH < 32 || canvasW0 < 32)
      throw new Error(say("Stitch failed: frames barely overlap vertically after alignment."));
    progress(0.32, say("Balancing exposure\u2026"));
    const LS = Math.min(1 / 8, Math.sqrt(4e6 / (canvasW0 * (maxV - vOrigin))));
    const lw = Math.max(16, Math.round(canvasW0 * LS));
    const lh = Math.max(16, Math.round((maxV - vOrigin) * LS));
    const lowWarps = [];
    const lowCovs = [];
    const lowRadius = [];
    for (let i = 0; i < n; i++) {
      const sScale = smalls[i].cols / sources[i].width;
      const { mapX, mapY, radius } = rotCylMaps(
        cv,
        RTs[i],
        focalWork * LS,
        uOrigin0 * LS,
        vOrigin * LS,
        lw,
        lh,
        focalWork * sScale,
        smalls[i].cols,
        smalls[i].rows,
        k1,
        k2
      );
      const warped = new cv.Mat();
      cv.remap(smalls[i], warped, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0));
      const solid = new cv.Mat(smalls[i].rows, smalls[i].cols, cv.CV_8UC1, new cv.Scalar(255));
      const cov = new cv.Mat();
      cv.remap(solid, cov, mapX, mapY, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
      freeAll(solid, mapX, mapY);
      lowWarps.push(warped);
      lowCovs.push(cov);
      lowRadius.push(radius);
    }
    freeAll(...smalls);
    progress(0.34, say("Matching exposures\u2026"));
    const expGamma = estimateExposureGamma(
      cv,
      lowWarps,
      lowCovs,
      sources.map((s) => s.exposure ?? null)
    );
    const lowPixels = lowWarps.map((m) => new Uint8Array(m.data));
    const lowCoverage = lowCovs.map((c) => new Uint8Array(c.data));
    const samples = collectSamples(lowPixels, lowCoverage, lowRadius);
    const refExposure = sources[mid].exposure;
    const exifGain = sources.map(
      (s) => refExposure && s.exposure ? Math.pow(refExposure / s.exposure, 1 / EXPOSURE_GAMMA) : null
    );
    const model = fitPhotometry(samples, n, mid, expGamma, exifGain);
    const gains = fitChannelGains(samples, model, n, mid);
    const output = holdHighlights(model);
    const corrections = frameCorrections(output, gains);
    const correctedLow = [];
    for (let i = 0; i < n; i++) {
      const corrected = correctPixels(lowPixels[i], lowRadius[i], corrections[i]);
      const out = new Uint8Array(corrected.length);
      for (let p = 0; p < out.length; p++) out[p] = clamp(Math.round(corrected[p]), 0, 255);
      correctedLow.push(out);
      lowWarps[i].delete();
      lowWarps[i] = cv.matFromArray(lh, lw, cv.CV_8UC3, out);
    }
    opts.onDebug?.("photometry", {
      samples: samples.length,
      exposureInit: expGamma,
      curves: output.curves,
      vignette: model.vignette,
      gains,
      mismatchBefore: overlapMismatch(lowPixels, lowCoverage, lw, lh),
      mismatchAfter: overlapMismatch(correctedLow, lowCoverage, lw, lh),
      lowWidth: lw,
      lowHeight: lh,
      lowWarps: correctedLow,
      lowCoverage
    });
    progress(0.36, say("Finding seams\u2026"));
    const feathers = lowCovs.map((c) => coverageWeight(cv, c));
    const seamW = opts.seams ? seamMasks(cv, lowWarps, lowCovs) : null;
    const seamCoarse = seamW ? blurRenormMasks(cv, seamW, lowCovs, lowWarps) : null;
    freeAll(...lowWarps);
    let uOrigin = uOrigin0;
    let canvasW = canvasW0;
    {
      const ly0 = clamp(Math.floor((top + 1) * LS), 0, lh - 1);
      const ly1 = clamp(Math.ceil((bottom - 1) * LS), ly0 + 1, lh);
      const covData = lowCovs.map((c) => new Uint8Array(c.data));
      const colCovered = (lx) => {
        for (let ly = ly0; ly < ly1; ly++) {
          let covered = false;
          for (let i = 0; i < n; i++)
            if (covData[i][ly * lw + lx] > 128) {
              covered = true;
              break;
            }
          if (!covered) return false;
        }
        return true;
      };
      let lx0 = 0;
      while (lx0 < lw - 1 && !colCovered(lx0)) lx0++;
      let lx1 = lw - 1;
      while (lx1 > lx0 && !colCovered(lx1)) lx1--;
      const trim0 = Math.ceil((lx0 + 1) / LS);
      const trim1 = Math.floor(lx1 / LS);
      if (trim1 - trim0 >= 64 && (trim0 > 0 || trim1 < canvasW0)) {
        uOrigin = uOrigin0 + trim0;
        canvasW = trim1 - trim0;
      }
    }
    const plan = planStrips(canvasW, canvasH, opts.memoryBudget);
    if (!plan)
      throw new Error(
        say("This panorama would be {width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.", { width: canvasW })
      );
    const { strips, levels, margin } = plan;
    const xTrim = uOrigin - uOrigin0;
    for (let si = 0; si < strips.length; si++) {
      const strip = strips[si];
      progress(0.4 + 0.5 * (si / strips.length), say("Blending {done}/{total}", { done: si + 1, total: strips.length }));
      const y0 = strip.y + top - margin;
      const padded = strip.h + 2 * margin;
      const num = new Array(levels + 1).fill(null);
      const den = new Array(levels + 1).fill(null);
      const bands = [];
      for (let i = 0; i < n; i++) {
        const x0 = clamp(Math.floor(spans[i].minU - uOrigin) - 4, 0, canvasW);
        const x1 = clamp(Math.ceil(spans[i].maxU - uOrigin) + 4, 0, canvasW);
        if (x1 - x0 < 4) continue;
        const { mapX, mapY, radius, yMin, yMax } = rotCylMaps(
          cv,
          RTs[i],
          focalWork,
          uOrigin + x0,
          vOrigin + y0,
          x1 - x0,
          padded,
          focalWork,
          sources[i].width,
          sources[i].height,
          k1,
          k2
        );
        if (!isFinite(yMin) || yMax - yMin < 1) {
          freeAll(mapX, mapY);
          continue;
        }
        const sy = clamp(Math.floor(yMin) - 2, 0, sources[i].height - 1);
        const syEnd = clamp(Math.ceil(yMax) + 2, sy + 1, sources[i].height);
        const srcCrop = await sources[i].decodeRows(sy, syEnd - sy);
        if (sy !== 0) {
          const md = mapY.data32F;
          for (let k = 0; k < md.length; k++) md[k] -= sy;
        }
        const band = new cv.Mat();
        cv.remap(srcCrop, band, mapX, mapY, cv.INTER_LINEAR, cv.BORDER_REFLECT);
        const solid = new cv.Mat(srcCrop.rows, srcCrop.cols, cv.CV_8UC1, new cv.Scalar(255));
        const cov = new cv.Mat();
        cv.remap(solid, cov, mapX, mapY, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
        freeAll(srcCrop, solid, mapX, mapY);
        const img = cv.matFromArray(
          padded,
          x1 - x0,
          cv.CV_32FC3,
          correctPixels(samplesOf(cv, band), radius, corrections[i], to255Scale(cv, band))
        );
        band.delete();
        bands.push({ frame: i, x0, x1, img, cov });
        await tick();
      }
      const coverageStrip = (b) => {
        const out = new cv.Mat(padded, canvasW, cv.CV_32FC1, new cv.Scalar(0));
        const dst = out.roi(new cv.Rect(b.x0, 0, b.x1 - b.x0, padded));
        b.cov.convertTo(dst, cv.CV_32FC1, 1 / 255);
        dst.delete();
        return out;
      };
      const weightStrip = (source, stripCov) => {
        const w = sampleLow(cv, source, LS, xTrim, y0, canvasW, padded);
        cv.multiply(w, stripCov, w);
        return w;
      };
      const compNum = new cv.Mat(padded, canvasW, cv.CV_32FC3, new cv.Scalar(0, 0, 0));
      const compDen = new cv.Mat(padded, canvasW, cv.CV_32FC1, new cv.Scalar(1e-4));
      for (const b of bands) {
        const stripCov = coverageStrip(b);
        const w = weightStrip((seamW ?? feathers)[b.frame], stripCov);
        const span = new cv.Rect(b.x0, 0, b.x1 - b.x0, padded);
        const wRoi = w.roi(span);
        const w3 = triple3(cv, wRoi);
        const term = new cv.Mat();
        cv.multiply(b.img, w3, term);
        const numRoi = compNum.roi(span);
        cv.add(numRoi, term, numRoi);
        const denRoi = compDen.roi(span);
        cv.add(denRoi, wRoi, denRoi);
        freeAll(stripCov, w, wRoi, w3, term, numRoi, denRoi);
      }
      const composite = new cv.Mat();
      {
        const den3 = triple3(cv, compDen);
        cv.divide(compNum, den3, composite);
        freeAll(den3, compNum, compDen);
      }
      for (const b of bands) {
        const strip32 = deepClone(cv, composite);
        {
          const dst = strip32.roi(new cv.Rect(b.x0, 0, b.x1 - b.x0, padded));
          b.img.copyTo(dst, b.cov);
          dst.delete();
        }
        const stripCov = coverageStrip(b);
        const wCoarse = weightStrip((seamCoarse ?? feathers)[b.frame], stripCov);
        const wFine = seamW ? weightStrip(seamW[b.frame], stripCov) : wCoarse;
        foldStrip(cv, strip32, wFine, wCoarse, num, den, levels);
        freeAll(strip32, stripCov, wCoarse);
        if (wFine !== wCoarse) wFine.delete();
        await tick();
      }
      composite.delete();
      for (const b of bands) freeAll(b.img, b.cov);
      const blended = finishStrip(cv, num, den, levels);
      freeAll(...num, ...den);
      const roi = blended.roi(new cv.Rect(0, margin, canvasW, strip.h));
      const u16 = new cv.Mat();
      roi.convertTo(u16, cv.CV_16UC3, 257);
      roi.delete();
      blended.delete();
      opts.emitStrip(strip.y, strip.h, canvasW, new Uint16Array(u16.data16U));
      u16.delete();
      await tick();
    }
    freeAll(...lowCovs, ...feathers, ...seamW ?? [], ...seamCoarse ?? []);
    progress(0.92, say("Assembling\u2026"));
    return { canvasW, canvasH, quarterTurn: turned.quarterTurn };
  }
  function triple3(cv, m) {
    const v = new cv.MatVector();
    v.push_back(m);
    v.push_back(m);
    v.push_back(m);
    const out = new cv.Mat();
    cv.merge(v, out);
    v.delete();
    return out;
  }
  function sampleLow(cv, low, LS, xFull, yFull, outW, outH) {
    const M = new cv.Mat(2, 3, cv.CV_64F);
    M.data64F.set([1 / LS, 0, -xFull, 0, 1 / LS, -yFull]);
    const out = new cv.Mat();
    cv.warpAffine(low, out, M, new cv.Size(outW, outH), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    M.delete();
    return out;
  }
  function rotCylMaps(cv, RT, fCanvas, uStart, vStart, outW, outH, fSrc, srcW, srcH, k1, k2) {
    const mapX = new cv.Mat(outH, outW, cv.CV_32FC1);
    const mapY = new cv.Mat(outH, outW, cv.CV_32FC1);
    const radius = new Float32Array(outW * outH);
    const cx = srcW / 2;
    const cy = srcH / 2;
    const halfDiagonal = Math.hypot(cx, cy);
    const sinTh = new Float64Array(outW);
    const cosTh = new Float64Array(outW);
    for (let c = 0; c < outW; c++) {
      const th = (uStart + c) / fCanvas;
      sinTh[c] = Math.sin(th);
      cosTh[c] = Math.cos(th);
    }
    const foldR2 = lensFoldRadius(k1, k2) ** 2;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (let r = 0; r < outH; r++) {
      const mx = mapX.data32F;
      const my = mapY.data32F;
      const vv = (vStart + r) / fCanvas;
      for (let c = 0; c < outW; c++) {
        const dx = sinTh[c];
        const dz = cosTh[c];
        const px = RT[0] * dx + RT[1] * vv + RT[2] * dz;
        const py = RT[3] * dx + RT[4] * vv + RT[5] * dz;
        const pz = RT[6] * dx + RT[7] * vv + RT[8] * dz;
        const idx = r * outW + c;
        if (pz < 0.05 || (px * px + py * py) / (pz * pz) >= foldR2) {
          mx[idx] = -1e4;
          my[idx] = -1e4;
          continue;
        }
        const dn = distortNorm(px / pz, py / pz, k1, k2);
        const x = fSrc * dn.x + cx;
        const y = fSrc * dn.y + cy;
        mx[idx] = x;
        my[idx] = y;
        if (x >= -2 && x <= srcW + 2 && y >= -2 && y <= srcH + 2) {
          radius[idx] = Math.hypot(x - cx, y - cy) / halfDiagonal;
          if (y < yMin) yMin = y;
          if (y > yMax) yMax = y;
        }
      }
    }
    return { mapX, mapY, radius, yMin, yMax };
  }
  function foldStrip(cv, img32, weightFine, weightCoarse, num, den, levels) {
    const lap = buildLaplacian(cv, img32, levels);
    const fine = buildGaussian(cv, weightFine, levels);
    const sameW = weightCoarse === weightFine;
    const coarse = sameW ? fine : buildGaussian(cv, weightCoarse, levels);
    const crossover = Math.max(1, levels - 2);
    for (let L = 0; L <= levels; L++) {
      const gw = L < crossover ? fine : coarse;
      const w3v = new cv.MatVector();
      w3v.push_back(gw[L]);
      w3v.push_back(gw[L]);
      w3v.push_back(gw[L]);
      const w3 = new cv.Mat();
      cv.merge(w3v, w3);
      const term = new cv.Mat();
      cv.multiply(lap[L], w3, term);
      if (!num[L]) {
        num[L] = deepClone(cv, term);
        den[L] = deepClone(cv, gw[L]);
      } else {
        cv.add(num[L], term, num[L]);
        cv.add(den[L], gw[L], den[L]);
      }
      freeAll(w3, term);
      w3v.delete();
    }
    freePyramid(lap);
    freePyramid(fine);
    if (!sameW) freePyramid(coarse);
  }
  function finishStrip(cv, num, den, levels) {
    const blended = [];
    for (let L = 0; L <= levels; L++) {
      const eps = new cv.Mat(den[L].rows, den[L].cols, cv.CV_32FC1, new cv.Scalar(1e-4));
      cv.add(den[L], eps, den[L]);
      eps.delete();
      const d3v = new cv.MatVector();
      d3v.push_back(den[L]);
      d3v.push_back(den[L]);
      d3v.push_back(den[L]);
      const d3 = new cv.Mat();
      cv.merge(d3v, d3);
      const b = new cv.Mat();
      cv.divide(num[L], d3, b);
      blended.push(b);
      d3.delete();
      d3v.delete();
    }
    const out = collapse(cv, blended);
    freePyramid(blended);
    return out;
  }

  // src/plan.ts
  var FEATURE_COUNTS = {
    normal: 4e3,
    high: 8e3,
    veryhigh: 16e3
  };
  function resolveProjection(p, frameCount) {
    if (p === "auto") return frameCount >= 3 ? "cylindrical" : "planar";
    return p;
  }
  var PROCESSING_PRESETS = [
    { value: "full", label: "Full resolution", longEdge: 0 },
    { value: "6000", label: "6000 px", longEdge: 6e3 },
    { value: "4000", label: "4000 px", longEdge: 4e3 },
    { value: "3000", label: "3000 px", longEdge: 3e3 },
    { value: "2000", label: "2000 px", longEdge: 2e3 }
  ];
  var WASM_BUDGET_BYTES = 85e7;
  var FOCUS_BYTES_PER_PX = 77;
  var HDR_BYTES_PER_PX_PER_FRAME = 4.2;
  var HDR_BYTES_PER_PX_TRANSIENT = 66.3;
  var PANO_MULTIBAND_BYTES_PER_CANVAS_PX = 110;
  var PANO_FEATHER_BYTES_PER_CANVAS_PX = 97;
  var PANO_BYTES_PER_SRC_PX = 6;
  function effectivePixels(w, h, capLongEdge) {
    const srcW = w > 0 ? w : 6e3;
    const srcH = h > 0 ? h : 4e3;
    const long = Math.max(srcW, srcH);
    if (!capLongEdge || long <= capLongEdge) return srcW * srcH;
    const s = capLongEdge / long;
    return Math.round(srcW * s) * Math.round(srcH * s);
  }
  function panoCanvasBytesPerPx(blend) {
    return blend === "feather" ? PANO_FEATHER_BYTES_PER_CANVAS_PX : PANO_MULTIBAND_BYTES_PER_CANVAS_PX;
  }
  function estimateBytes(mode, frames, capLongEdge, panoBlend) {
    const px = frames.map((f) => effectivePixels(f.width, f.height, capLongEdge));
    const maxPx = Math.max(...px, 1);
    const sumPx = px.reduce((a, b) => a + b, 0);
    if (mode === "focus") return maxPx * FOCUS_BYTES_PER_PX;
    if (mode === "hdr")
      return sumPx * HDR_BYTES_PER_PX_PER_FRAME + maxPx * HDR_BYTES_PER_PX_TRANSIENT;
    return sumPx * 0.85 * panoCanvasBytesPerPx(panoBlend) + sumPx * PANO_BYTES_PER_SRC_PX;
  }
  function preflightMemory(mode, frames, capLongEdge, panoBlend = "multiband", panoProjection = "auto") {
    if (mode === "pano" && resolveProjection(panoProjection, frames.length) === "cylindrical") {
      const widths = frames.map((f) => {
        const srcW = f.width > 0 ? f.width : 6e3;
        const long = Math.max(srcW, f.height > 0 ? f.height : 4e3);
        const s = capLongEdge && long > capLongEdge ? capLongEdge / long : 1;
        return srcW * s * 0.95;
      });
      const canvasW = widths.reduce((a, b) => a + b, 0);
      const minStripBytes = canvasW * 24 * 128;
      if (minStripBytes <= WASM_BUDGET_BYTES * 0.6)
        return { ok: true, estimatedBytes: minStripBytes };
      return {
        ok: false,
        estimatedBytes: minStripBytes,
        reason: say("This panorama would be ~{width} px wide \u2014 too wide to blend even in strips. Lower the Working resolution or split the row.", {
          width: Math.round(canvasW)
        })
      };
    }
    const estimatedBytes = estimateBytes(mode, frames, capLongEdge, panoBlend);
    if (estimatedBytes <= WASM_BUDGET_BYTES) return { ok: true, estimatedBytes };
    const suggestion = PROCESSING_PRESETS.filter((p) => p.longEdge > 0).sort((a, b) => b.longEdge - a.longEdge).find((p) => estimateBytes(mode, frames, p.longEdge, panoBlend) <= WASM_BUDGET_BYTES);
    const need = Math.round(estimatedBytes / 1e6);
    return {
      ok: false,
      estimatedBytes,
      reason: suggestion ? say(MODE_TEXT[mode].tooBig, { size: need, preset: suggestion.label }) : say(MODE_TEXT[mode].tooBigAtAny, { size: need })
    };
  }

  // src/pano.ts
  function invert(cv, m) {
    const out = new cv.Mat();
    cv.invert(m, out, cv.DECOMP_LU ?? 1);
    return out;
  }
  function eye3(cv) {
    return cv.Mat.eye(3, 3, cv.CV_64F);
  }
  function transformedCorners(cv, H, w, h) {
    const src = new cv.Mat(4, 1, cv.CV_32FC2);
    const s = src.data32F;
    s.set([0, 0, w, 0, w, h, 0, h]);
    const dst = new cv.Mat();
    const H32 = new cv.Mat();
    H.convertTo(H32, cv.CV_32F);
    cv.perspectiveTransform(src, dst, H32);
    const out = [];
    for (let i = 0; i < 4; i++) out.push([dst.data32F[i * 2], dst.data32F[i * 2 + 1]]);
    freeAll(src, dst, H32);
    return out;
  }
  function meanLuma(cv, frame) {
    const small = new cv.Mat();
    const size = new cv.Size(
      Math.max(1, Math.round(frame.cols / 8)),
      Math.max(1, Math.round(frame.rows / 8))
    );
    cv.resize(frame, small, size, 0, 0, cv.INTER_AREA);
    const gray = toGray(cv, small);
    const m = cv.mean(gray);
    const v = m[0];
    freeAll(small, gray);
    return v;
  }
  function warpFrameAndWeight(cv, frame, W, canvasW, canvasH, gain) {
    const f32 = toFloat255(cv, frame, gain);
    const warped = new cv.Mat();
    cv.warpPerspective(
      f32,
      warped,
      W,
      new cv.Size(canvasW, canvasH),
      cv.INTER_LINEAR,
      cv.BORDER_CONSTANT,
      new cv.Scalar(0, 0, 0)
    );
    f32.delete();
    const solid = new cv.Mat(frame.rows, frame.cols, cv.CV_8UC1, new cv.Scalar(255));
    const covF = new cv.Mat();
    cv.warpPerspective(
      solid,
      covF,
      W,
      new cv.Size(canvasW, canvasH),
      cv.INTER_NEAREST,
      cv.BORDER_CONSTANT,
      new cv.Scalar(0)
    );
    solid.delete();
    const covBin = new cv.Mat();
    cv.threshold(covF, covBin, 1, 255, cv.THRESH_BINARY);
    const weight = new cv.Mat();
    cv.distanceTransform(covBin, weight, cv.DIST_L2, 3);
    freeAll(covF, covBin);
    return { warped, weight };
  }
  function foldMultiband(cv, warped, weightFine, weightCoarse, levels, num, den) {
    const lap = buildLaplacian(cv, warped, levels);
    const fine = buildGaussian(cv, weightFine, levels);
    const sameW = weightCoarse === weightFine;
    const coarse = sameW ? fine : buildGaussian(cv, weightCoarse, levels);
    const crossover = Math.max(1, levels - 2);
    for (let L = 0; L <= levels; L++) {
      const gw = L < crossover ? fine : coarse;
      const w3v = new cv.MatVector();
      w3v.push_back(gw[L]);
      w3v.push_back(gw[L]);
      w3v.push_back(gw[L]);
      const w3 = new cv.Mat();
      cv.merge(w3v, w3);
      const term = new cv.Mat();
      cv.multiply(lap[L], w3, term);
      if (!num[L]) {
        num[L] = deepClone(cv, term);
        den[L] = deepClone(cv, gw[L]);
      } else {
        cv.add(num[L], term, num[L]);
        cv.add(den[L], gw[L], den[L]);
      }
      freeAll(w3, term);
      w3v.delete();
    }
    freePyramid(lap);
    freePyramid(fine);
    if (!sameW) freePyramid(coarse);
  }
  function finishMultiband(cv, num, den, levels) {
    const blended = [];
    for (let L = 0; L <= levels; L++) {
      const eps = new cv.Mat(den[L].rows, den[L].cols, cv.CV_32FC1, new cv.Scalar(1e-4));
      cv.add(den[L], eps, den[L]);
      eps.delete();
      const d3v = new cv.MatVector();
      d3v.push_back(den[L]);
      d3v.push_back(den[L]);
      d3v.push_back(den[L]);
      const d3 = new cv.Mat();
      cv.merge(d3v, d3);
      const b = new cv.Mat();
      cv.divide(num[L], d3, b);
      blended.push(b);
      freeAll(d3);
      d3v.delete();
    }
    const result = collapse(cv, blended);
    freePyramid(blended);
    return result;
  }
  function autoCrop(cv, img, coverage) {
    const bin = new cv.Mat();
    cv.threshold(coverage, bin, 0.5, 255, cv.THRESH_BINARY);
    const bin8 = new cv.Mat();
    bin.convertTo(bin8, cv.CV_8U);
    bin.delete();
    const bbox = cv.boundingRect(bin8);
    if (bbox.width <= 0 || bbox.height <= 0) {
      bin8.delete();
      return deepClone(cv, img);
    }
    const scale = Math.min(1, Math.sqrt(15e5 / (bin8.cols * bin8.rows)));
    const mw = Math.max(2, Math.round(bin8.cols * scale));
    const mh = Math.max(2, Math.round(bin8.rows * scale));
    const small = new cv.Mat();
    cv.resize(bin8, small, new cv.Size(mw, mh), 0, 0, cv.INTER_AREA);
    const mask = new Uint8Array(small.data);
    small.delete();
    bin8.delete();
    const r = largestInteriorRect(mask, mw, mh, 250);
    const inset = 2;
    let rect = new cv.Rect(
      Math.round((r.x + inset) / scale),
      Math.round((r.y + inset) / scale),
      Math.round(Math.max(0, r.w - 2 * inset) / scale),
      Math.round(Math.max(0, r.h - 2 * inset) / scale)
    );
    const minArea = 0.35 * bbox.width * bbox.height;
    if (rect.width * rect.height < minArea) rect = bbox;
    rect.x = clamp(rect.x, 0, img.cols - 1);
    rect.y = clamp(rect.y, 0, img.rows - 1);
    rect.width = clamp(rect.width, 1, img.cols - rect.x);
    rect.height = clamp(rect.height, 1, img.rows - rect.y);
    const roi = img.roi(rect);
    const out = deepClone(cv, roi);
    roi.delete();
    return out;
  }
  async function stitchPanorama(cv, frames, opts) {
    const n = frames.length;
    if (n < 2) throw new Error(say("Panorama stitching needs at least 2 photos."));
    opts.onProgress?.(0.15, say("Detecting overlaps\u2026"));
    const grays = frames.map((f) => {
      const gray = toGray(cv, f);
      const norm = normalizeForFeatures(cv, gray);
      gray.delete();
      return norm;
    });
    const cumulative = [eye3(cv)];
    try {
      for (let i = 0; i < n - 1; i++) {
        const homo = homographyBetween(cv, grays[i], grays[i + 1], {
          nfeatures: opts.nfeatures ?? 6e3
        });
        if (!homo || homo.inliers < 20) {
          if (homo) homo.H.delete();
          throw new Error(
            say("Couldn't find enough overlap between image {first} and {second}. Ensure the photos are in order and overlap by ~30%.", {
              first: i + 1,
              second: i + 2
            })
          );
        }
        const next = matmul3(cv, cumulative[i], homo.H);
        homo.H.delete();
        cumulative.push(next);
        opts.onProgress?.(0.15 + 0.15 * ((i + 1) / (n - 1)), say("Matching {done}/{total}", { done: i + 1, total: n - 1 }));
        await tick();
      }
    } finally {
      freeAll(...grays);
    }
    const m = n >> 1;
    const cmInv = invert(cv, cumulative[m]);
    const href = cumulative.map((c) => matmul3(cv, cmInv, c));
    cmInv.delete();
    freeAll(...cumulative);
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let j = 0; j < n; j++) {
      for (const [x, y] of transformedCorners(cv, href[j], frames[j].cols, frames[j].rows)) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
    const canvasW = Math.ceil(maxX - minX);
    const canvasH = Math.ceil(maxY - minY);
    if (!isFinite(canvasW) || !isFinite(canvasH) || canvasW < 1 || canvasH < 1) {
      freeAll(...href);
      throw new Error(say("Stitch failed: degenerate alignment produced an invalid canvas."));
    }
    if (canvasW * canvasH / 1e6 > opts.maxCanvasMP) {
      freeAll(...href);
      throw new Error(
        say("Panorama canvas would be {size} MP (limit {limit} MP). Lower the processing size or select fewer frames.", {
          size: (canvasW * canvasH / 1e6).toFixed(0),
          limit: opts.maxCanvasMP
        })
      );
    }
    if (opts.memoryBudget) {
      const canvasPx = canvasW * canvasH;
      const srcBytes = frames.reduce((a, f) => a + f.cols * f.rows * bytesPerPixel(cv, f), 0);
      const needed = canvasPx * panoCanvasBytesPerPx(opts.blend) + srcBytes;
      if (needed > opts.memoryBudget) {
        freeAll(...href);
        const mp = (canvasPx / 1e6).toFixed(0);
        throw new Error(
          opts.blend === "multiband" ? say("After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Try the Feather blend, or a lower Working resolution.", { size: mp }) : say("After alignment the panorama canvas is {size} MP \u2014 too large to blend in memory. Lower the Working resolution and try again.", { size: mp })
        );
      }
    }
    const T = eye3(cv);
    T.data64F[2] = -minX;
    T.data64F[5] = -minY;
    const warpMats = href.map((h) => matmul3(cv, T, h));
    T.delete();
    freeAll(...href);
    const expGamma = (opts.exposureGains ?? new Array(n).fill(1)).map(
      (g) => Math.pow(g, 1 / EXPOSURE_GAMMA)
    );
    const gains = expGamma.slice();
    {
      const refMean = (meanLuma(cv, frames[m]) || 1) * expGamma[m];
      for (let j = 0; j < n; j++) {
        const mj = (meanLuma(cv, frames[j]) || refMean / expGamma[j]) * expGamma[j];
        gains[j] = expGamma[j] * clamp(refMean / mj, 0.5, 2);
      }
    }
    let seamWeights = null;
    let seamCoarseW = null;
    if (opts.seams) {
      const LSW = Math.min(1, Math.sqrt(4e6 / (canvasW * canvasH)));
      const lw = Math.max(16, Math.round(canvasW * LSW));
      const lh = Math.max(16, Math.round(canvasH * LSW));
      const S = eye3(cv);
      S.data64F[0] = LSW;
      S.data64F[4] = LSW;
      const lowWarps = [];
      const lowCovs = [];
      for (let j = 0; j < n; j++) {
        const M = matmul3(cv, S, warpMats[j]);
        const g8 = to8BitProxy(cv, frames[j], gains[j]);
        const warped = new cv.Mat();
        cv.warpPerspective(g8, warped, M, new cv.Size(lw, lh), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0));
        g8.delete();
        const solid = new cv.Mat(frames[j].rows, frames[j].cols, cv.CV_8UC1, new cv.Scalar(255));
        const cov = new cv.Mat();
        cv.warpPerspective(solid, cov, M, new cv.Size(lw, lh), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
        freeAll(solid, M);
        lowWarps.push(warped);
        lowCovs.push(cov);
      }
      seamWeights = seamMasks(cv, lowWarps, lowCovs);
      seamCoarseW = blurRenormMasks(cv, seamWeights, lowCovs, lowWarps);
      freeAll(...lowWarps, ...lowCovs);
      S.delete();
    }
    const levels = pyramidLevels(canvasW, canvasH);
    const useMB = opts.blend === "multiband";
    const num = new Array(levels + 1).fill(null);
    const den = new Array(levels + 1).fill(null);
    let weightedSum = null;
    let sumW = null;
    const coverage = new cv.Mat(canvasH, canvasW, cv.CV_32FC1, new cv.Scalar(0));
    for (let j = 0; j < n; j++) {
      const { warped, weight: featherW } = warpFrameAndWeight(
        cv,
        frames[j],
        warpMats[j],
        canvasW,
        canvasH,
        gains[j]
      );
      let weight = featherW;
      let coarseW = featherW;
      if (seamWeights && seamCoarseW) {
        const up = new cv.Mat();
        cv.resize(seamWeights[j], up, new cv.Size(canvasW, canvasH), 0, 0, cv.INTER_LINEAR);
        weight = up;
        const upC = new cv.Mat();
        cv.resize(seamCoarseW[j], upC, new cv.Size(canvasW, canvasH), 0, 0, cv.INTER_LINEAR);
        featherW.delete();
        coarseW = upC;
      }
      cv.add(coverage, weight, coverage);
      if (useMB) {
        foldMultiband(cv, warped, weight, coarseW, levels, num, den);
      } else {
        const w3v = new cv.MatVector();
        w3v.push_back(weight);
        w3v.push_back(weight);
        w3v.push_back(weight);
        const w3 = new cv.Mat();
        cv.merge(w3v, w3);
        const contrib = new cv.Mat();
        cv.multiply(warped, w3, contrib);
        if (!weightedSum) {
          weightedSum = deepClone(cv, contrib);
          sumW = deepClone(cv, weight);
        } else {
          cv.add(weightedSum, contrib, weightedSum);
          cv.add(sumW, weight, sumW);
        }
        freeAll(w3, contrib);
        w3v.delete();
      }
      freeAll(warped, weight);
      if (coarseW !== weight) coarseW.delete();
      opts.onProgress?.(0.35 + 0.5 * ((j + 1) / n), say("Blending {done}/{total}", { done: j + 1, total: n }));
      await tick();
    }
    if (seamWeights) freeAll(...seamWeights);
    if (seamCoarseW) freeAll(...seamCoarseW);
    freeAll(...warpMats);
    opts.onProgress?.(0.9, say("Collapsing blend\u2026"));
    await tick();
    let blended;
    if (useMB) {
      blended = finishMultiband(cv, num, den, levels);
      freeAll(...num, ...den);
    } else {
      const eps = new cv.Mat(sumW.rows, sumW.cols, cv.CV_32FC1, new cv.Scalar(1e-4));
      cv.add(sumW, eps, sumW);
      eps.delete();
      const w3v = new cv.MatVector();
      w3v.push_back(sumW);
      w3v.push_back(sumW);
      w3v.push_back(sumW);
      const w3 = new cv.Mat();
      cv.merge(w3v, w3);
      blended = new cv.Mat();
      cv.divide(weightedSum, w3, blended);
      freeAll(weightedSum, sumW, w3);
      w3v.delete();
    }
    const cropped = autoCrop(cv, blended, coverage);
    freeAll(blended, coverage);
    return cropped;
  }

  // src/naming.ts
  function naturalCompare(a, b) {
    return a.localeCompare(b, void 0, { numeric: true, sensitivity: "base" });
  }

  // src/pipeline.ts
  async function decodeOne(cv, input, cap, matchW = 0, matchH = 0) {
    const mat = await loadFrame16(cv, input.blob, cap);
    if (matchW > 0 && matchH > 0 && (mat.cols !== matchW || mat.rows !== matchH)) {
      const resized = new cv.Mat();
      cv.resize(mat, resized, new cv.Size(matchW, matchH), 0, 0, cv.INTER_AREA);
      mat.delete();
      return resized;
    }
    return mat;
  }
  async function decodeFrames(cv, inputs, mode, cap, onProgress) {
    const frames = [];
    for (let i = 0; i < inputs.length; i++) {
      const matchTo = mode !== "pano" && frames.length > 0 ? frames[0] : null;
      frames.push(
        await decodeOne(cv, inputs[i], cap, matchTo?.cols ?? 0, matchTo?.rows ?? 0)
      );
      onProgress(0.02 + 0.1 * ((i + 1) / inputs.length), say("Decoding {done}/{total}", { done: i + 1, total: inputs.length }));
      await tick();
    }
    return frames;
  }
  async function runStack(cv, inputs, opts, onProgress, io) {
    const ordered = opts.mode === "pano" ? [...inputs].sort((a, b) => naturalCompare(a.filename, b.filename)) : inputs;
    const pre = preflightMemory(
      opts.mode,
      ordered,
      opts.processingLongEdge,
      opts.panoBlend,
      opts.panoProjection
    );
    if (!pre.ok) throw new Error(pre.reason);
    const stageProgress = (frac, msg) => onProgress(Math.min(0.9, frac), msg);
    if (opts.mode === "pano" && resolveProjection(opts.panoProjection, ordered.length) === "cylindrical") {
      if (!io) throw new Error("Cylindrical stitching requires the worker pipeline.");
      const sources = ordered.map((input) => {
        const long = Math.max(input.width, input.height);
        const s = opts.processingLongEdge && long > opts.processingLongEdge ? opts.processingLongEdge / long : 1;
        const workW = Math.max(1, Math.round(input.width * s));
        const workH = Math.max(1, Math.round(input.height * s));
        return {
          width: workW,
          height: workH,
          focal35: input.focal35,
          exposure: exposureFromExif(input.shutterSeconds, input.aperture, input.iso) ?? void 0,
          decodeRows: (sy, sh) => io.decodeRows(input, sy, sh, workW, workH),
          decodeSmall: (edge) => io.decodeSmall(input, edge)
        };
      });
      const { canvasW, canvasH, quarterTurn } = await stitchCylindrical(cv, sources, {
        nfeatures: FEATURE_COUNTS[opts.featureDensity],
        straighten: opts.panoStraighten,
        seams: opts.panoSeams,
        memoryBudget: WASM_BUDGET_BYTES,
        emitStrip: io.emitStrip,
        onProgress: stageProgress
      });
      onProgress(1, say("Done"));
      return { kind: "strips", width: canvasW, height: canvasH, quarterTurn };
    }
    let hero;
    if (opts.mode === "focus") {
      let refW = 0;
      let refH = 0;
      const getFrame = async (i) => {
        const mat = await decodeOne(cv, ordered[i], opts.processingLongEdge, refW, refH);
        if (refW === 0) {
          refW = mat.cols;
          refH = mat.rows;
        }
        return mat;
      };
      hero = await focusStack(cv, getFrame, ordered.length, {
        align: opts.focusAlign,
        method: opts.focusMethod,
        contrastRadius: opts.focusContrastRadius,
        onProgress: stageProgress
      });
    } else {
      onProgress(0.02, say("Decoding sources\u2026"));
      const frames = await decodeFrames(cv, ordered, opts.mode, opts.processingLongEdge, onProgress);
      try {
        if (opts.mode === "hdr") {
          const exposureTimes = ordered.map((i) => i.shutterSeconds ?? null);
          hero = await hdrMerge(cv, frames, {
            align: opts.hdrAlign,
            method: opts.hdrMethod,
            tonemap: opts.hdrTonemap,
            deghost: opts.hdrDeghost,
            exposureTimes,
            release: true,
            // the frames are freed below too; freeAll skips them
            onProgress: stageProgress
          });
        } else {
          const expos = ordered.map((i) => exposureFromExif(i.shutterSeconds, i.aperture, i.iso));
          let exposureGains;
          if (expos.every((e) => e != null && e > 0)) {
            const sorted = [...expos].sort((a, b) => a - b);
            const ref = sorted[sorted.length >> 1];
            exposureGains = expos.map((e) => clamp(ref / e, 1 / 64, 64));
          }
          hero = await stitchPanorama(cv, frames, {
            blend: opts.panoBlend,
            seams: opts.panoSeams,
            exposureGains,
            nfeatures: FEATURE_COUNTS[opts.featureDensity],
            maxCanvasMP: opts.panoMaxCanvasMP,
            memoryBudget: WASM_BUDGET_BYTES,
            onProgress: stageProgress
          });
        }
      } finally {
        freeAll(...frames);
      }
    }
    onProgress(0.92, say("Encoding output\u2026"));
    await tick();
    const width = hero.cols;
    const height = hero.rows;
    const blob = await encodeOutput(cv, hero, opts.output, opts.jpegQuality);
    const thumbnail = await makeThumbnailBlob(cv, hero);
    hero.delete();
    onProgress(1, say("Done"));
    return { blob, width, height, format: opts.output, thumbnail };
  }

  // src/worker.ts
  var scope = self;
  var isThenable = (v) => "then" in v && typeof v.then === "function";
  var cvPromise = null;
  function ensureCV(vendorUrl) {
    if (cvPromise) return cvPromise;
    cvPromise = (async () => {
      importScripts(vendorUrl);
      const defined = scope.cv;
      if (!defined) throw new Error("OpenCV loaded but did not define cv");
      const mod = isThenable(defined) ? await defined : defined;
      if (typeof mod.Mat !== "function") {
        await new Promise((resolve, reject) => {
          const timer = setTimeout(
            () => reject(new Error("OpenCV runtime failed to initialize within 60s")),
            6e4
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
          }
        });
      }
      scope.cv = mod;
      return mod;
    })().catch((err) => {
      cvPromise = null;
      throw err instanceof Error ? err : new Error(String(err));
    });
    return cvPromise;
  }
  function describeError(err) {
    let msg;
    if (typeof err === "number") {
      const cv = scope.cv;
      msg = `OpenCV error #${err}`;
      try {
        if (cv && !isThenable(cv) && typeof cv.exceptionFromPtr === "function") {
          const ex = cv.exceptionFromPtr(err);
          if (ex?.msg) msg = `OpenCV: ${ex.msg}`;
        }
      } catch {
      }
    } else {
      msg = err?.message ?? String(err);
    }
    if (/insufficient memory|outofmemory|failed to allocate|cannot enlarge memory|out of memory|aborted/i.test(msg))
      return say("Ran out of processing memory. Lower the Working resolution in the Stacking panel (Output section) and try again.");
    return msg;
  }
  function makeIO(cv) {
    return {
      async decodeRows(input, syWork, shWork, workW, workH) {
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
      }
    };
  }
  self.onmessage = async (e) => {
    const m = e.data;
    if (!m || m.type !== "run") return;
    setTemplates(m.messages);
    const progress = (frac, msg) => postMessage({ type: "progress", frac, msg });
    try {
      if (!cvPromise) progress(0, say("Loading image engine (first run)\u2026"));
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
          format: result.format
        });
      }
    } catch (err) {
      postMessage({ type: "error", message: describeError(err) });
    }
  };
})();
