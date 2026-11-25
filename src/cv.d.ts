// A focused typing for the slice of OpenCV.js this extension uses. OpenCV.js is a
// dynamically-typed Emscripten module (a genuine runtime/wasm boundary), so the
// surface is typed where it aids readability and left `any` where the C++ bindings
// are inherently untyped. Everything funnels through this one file so the pipeline
// code reads against named shapes instead of scattering `any`.

/* eslint-disable @typescript-eslint/no-explicit-any */

export interface Mat {
  rows: number;
  cols: number;
  data: Uint8Array; // 8U view
  data8S: Int8Array;
  data16U: Uint16Array;
  data16S: Int16Array;
  data32S: Int32Array;
  data32F: Float32Array;
  data64F: Float64Array;
  delete(): void;
  isDeleted(): boolean;
  clone(): Mat;
  type(): number;
  channels(): number;
  depth(): number;
  empty(): boolean;
  size(): { width: number; height: number };
  roi(rect: Rect): Mat;
  copyTo(dst: Mat, mask?: Mat): void;
  convertTo(dst: Mat, rtype: number, alpha?: number, beta?: number): void;
  ucharPtr(row: number, col: number): Uint8Array;
  floatPtr(row: number, col: number): Float32Array;
  doublePtr(row: number, col: number): Float64Array;
  intPtr(row: number, col: number): Int32Array;
  setTo(value: Scalar, mask?: Mat): void;
}

export interface MatVector {
  size(): number;
  get(i: number): Mat;
  push_back(m: Mat): void;
  delete(): void;
}

export interface KeyPoint {
  pt: { x: number; y: number };
  size: number;
  angle: number;
  response: number;
  octave: number;
  class_id: number;
}

export interface KeyPointVector {
  size(): number;
  get(i: number): KeyPoint;
  delete(): void;
}

export interface DMatch {
  queryIdx: number;
  trainIdx: number;
  imgIdx: number;
  distance: number;
}

export interface DMatchVector {
  size(): number;
  get(i: number): DMatch;
  delete(): void;
}

export interface DMatchVectorVector {
  size(): number;
  get(i: number): DMatchVector;
  delete(): void;
}

export interface Scalar {
  [i: number]: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Size {
  width: number;
  height: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface TermCriteria {
  type: number;
  maxCount: number;
  epsilon: number;
}

// The Emscripten module. Members not explicitly typed here are still callable via
// the index signature; the ones spelled out are the hot-path calls in this
// extension, typed so the pipelines read clearly.
export interface CV {
  Mat: {
    new (): Mat;
    new (rows: number, cols: number, type: number): Mat;
    new (rows: number, cols: number, type: number, scalar: Scalar): Mat;
    zeros(rows: number, cols: number, type: number): Mat;
    ones(rows: number, cols: number, type: number): Mat;
    eye(rows: number, cols: number, type: number): Mat;
  };
  MatVector: { new (): MatVector };
  KeyPointVector: { new (): KeyPointVector };
  DMatchVector: { new (): DMatchVector };
  DMatchVectorVector: { new (): DMatchVectorVector };
  Size: { new (w: number, h: number): Size };
  Point: { new (x: number, y: number): Point };
  Rect: { new (x: number, y: number, w: number, h: number): Rect };
  Scalar: { new (...v: number[]): Scalar };
  TermCriteria: { new (type: number, maxCount: number, epsilon: number): TermCriteria };
  ORB: { new (nfeatures?: number): any };
  CLAHE: {
    new (clipLimit: number, tileGridSize: Size): { apply(src: Mat, dst: Mat): void; delete(): void };
  };
  BFMatcher: { new (normType?: number, crossCheck?: boolean): any };

  matFromImageData(img: { data: Uint8ClampedArray; width: number; height: number }): Mat;

  // Constants (subset). Real values come from the loaded module at runtime.
  CV_8U: number;
  CV_8UC1: number;
  CV_8UC3: number;
  CV_8UC4: number;
  CV_16U: number;
  CV_16UC3: number;
  CV_32F: number;
  CV_32FC1: number;
  CV_32FC3: number;
  CV_64F: number;
  COLOR_RGBA2RGB: number;
  COLOR_RGB2RGBA: number;
  COLOR_RGBA2GRAY: number;
  COLOR_RGB2GRAY: number;
  COLOR_GRAY2RGB: number;
  NORM_HAMMING: number;
  NORM_L2: number;
  NORM_MINMAX: number;
  RANSAC: number;
  RHO: number;
  LMEDS: number;
  INTER_LINEAR: number;
  INTER_CUBIC: number;
  INTER_NEAREST: number;
  INTER_AREA: number;
  BORDER_REFLECT: number;
  BORDER_REFLECT101: number;
  BORDER_CONSTANT: number;
  BORDER_REPLICATE: number;
  BORDER_TRANSPARENT: number;
  MOTION_TRANSLATION: number;
  MOTION_EUCLIDEAN: number;
  MOTION_AFFINE: number;
  MOTION_HOMOGRAPHY: number;
  // TermCriteria flags live under the class name in the Emscripten build; the
  // classic TERM_CRITERIA_* spellings are undefined at runtime.
  TermCriteria_EPS: number;
  TermCriteria_COUNT: number;
  DIST_L2: number;

  onRuntimeInitialized?: () => void;

  // The dynamic tail: any cv.* function not spelled out above.
  [key: string]: any;
}
