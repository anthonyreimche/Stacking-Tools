// A focused typing for the slice of OpenCV.js this extension uses. OpenCV.js is a
// dynamically-typed Emscripten module (a genuine runtime/wasm boundary), so only
// the members the pipelines call are declared, with the argument shapes they
// pass. Everything funnels through this one file so the pipeline code reads
// against named shapes.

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

export interface ORB {
  detectAndCompute(img: Mat, mask: Mat, kp: KeyPointVector, desc: Mat): void;
  delete(): void;
}

export interface BFMatcher {
  knnMatch(a: Mat, b: Mat, out: DMatchVectorVector, k: number): void;
  match(a: Mat, b: Mat, out: DMatchVector): void;
  delete(): void;
}

export interface CalibrateDebevec {
  process(src: MatVector, dst: Mat, times: Mat): void;
  delete(): void;
}

export interface Tonemap {
  process(src: Mat, dst: Mat): void;
  delete(): void;
}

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
  ORB: { new (nfeatures?: number): ORB };
  CLAHE: {
    new (clipLimit: number, tileGridSize: Size): { apply(src: Mat, dst: Mat): void; delete(): void };
  };
  BFMatcher: { new (normType?: number, crossCheck?: boolean): BFMatcher };
  CalibrateDebevec: { new (samples?: number, lambda?: number, random?: boolean): CalibrateDebevec };
  /** Not in every OpenCV.js build: probe with typeof before constructing. */
  TonemapDrago?: { new (gamma?: number, saturation?: number, bias?: number): Tonemap };
  TonemapMantiuk?: { new (gamma?: number, scale?: number, saturation?: number): Tonemap };

  matFromArray(rows: number, cols: number, type: number, data: ArrayLike<number>): Mat;

  matFromImageData(img: { data: Uint8ClampedArray; width: number; height: number }): Mat;

  add(a: Mat, b: Mat, dst: Mat): void;
  subtract(a: Mat, b: Mat, dst: Mat): void;
  multiply(a: Mat, b: Mat, dst: Mat): void;
  divide(a: Mat, b: Mat, dst: Mat): void;
  absdiff(a: Mat, b: Mat, dst: Mat): void;
  bitwise_and(a: Mat, b: Mat, dst: Mat): void;
  compare(a: Mat, b: Mat, dst: Mat, cmpop: number): void;
  sqrt(src: Mat, dst: Mat): void;
  exp(src: Mat, dst: Mat): void;
  split(src: Mat, dst: MatVector): void;
  merge(src: MatVector, dst: Mat): void;
  mean(src: Mat, mask?: Mat): Scalar;
  gemm(a: Mat, b: Mat, alpha: number, c: Mat, beta: number, dst: Mat, flags: number): void;
  invert(src: Mat, dst: Mat, flags: number): number;
  cvtColor(src: Mat, dst: Mat, code: number): void;
  equalizeHist(src: Mat, dst: Mat): void;
  threshold(src: Mat, dst: Mat, thresh: number, maxval: number, type: number): number;
  GaussianBlur(src: Mat, dst: Mat, ksize: Size, sigmaX: number): void;
  Laplacian(src: Mat, dst: Mat, ddepth: number, ksize?: number): void;
  getStructuringElement(shape: number, ksize: Size): Mat;
  dilate(src: Mat, dst: Mat, kernel: Mat): void;
  distanceTransform(src: Mat, dst: Mat, distanceType: number, maskSize: number): void;
  boundingRect(points: Mat): Rect;
  resize(src: Mat, dst: Mat, dsize: Size, fx: number, fy: number, interpolation: number): void;
  pyrDown(src: Mat, dst: Mat): void;
  pyrUp(src: Mat, dst: Mat, dstsize: Size): void;
  remap(src: Mat, dst: Mat, mapX: Mat, mapY: Mat, interpolation: number, borderMode: number, borderValue?: Scalar): void;
  warpAffine(src: Mat, dst: Mat, M: Mat, dsize: Size, flags: number, borderMode: number, borderValue?: Scalar): void;
  warpPerspective(src: Mat, dst: Mat, M: Mat, dsize: Size, flags: number, borderMode: number, borderValue?: Scalar): void;
  perspectiveTransform(src: Mat, dst: Mat, M: Mat): void;
  findHomography(src: Mat, dst: Mat, method: number, ransacReprojThreshold: number, mask: Mat): Mat;
  findTransformECC(
    template: Mat,
    input: Mat,
    warp: Mat,
    motionType: number,
    criteria: TermCriteria,
    mask: Mat,
    gaussFiltSize: number,
  ): number;
  /** Reads a cv::Exception that crossed the wasm boundary as a heap pointer.
   *  Not in every build. */
  exceptionFromPtr?(ptr: number): { msg?: string } | undefined;

  // Constants (subset). Real values come from the loaded module at runtime.
  CV_8U: number;
  CV_8UC1: number;
  CV_8UC3: number;
  CV_8UC4: number;
  CV_16U: number;
  CV_16UC3: number;
  CV_32F: number;
  CV_32FC1: number;
  CV_32FC2: number;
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
  CMP_GT: number;
  THRESH_BINARY: number;
  THRESH_BINARY_INV: number;
  MORPH_ELLIPSE: number;
  /** Not in every build. */
  DECOMP_LU?: number;

  onRuntimeInitialized?: () => void;
}
