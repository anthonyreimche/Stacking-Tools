// Graph-cut seam finding — the boundary between two frames as a MINIMUM CUT.
//
// A dynamic-programming seam is a single column path (±1 px of drift per row):
// structurally near-vertical, unable to route around objects, and blind to
// where a cut would be visible. The min-cut formulation labels every contested
// overlap pixel mosaic/new so that the total cost of the label BOUNDARY is
// minimal, where the cost of cutting between two neighbouring pixels is their
// photometric disagreement divided by the local gradient energy:
//
//   cut(p,q) = (diff(p) + diff(q) + ε_d) / (grad(p) + grad(q) + ε_g)
//
// — cheap where the frames agree, cheap along strong edges (a discontinuity
// hides in texture; the eye can't see it), expensive across smooth regions
// like sky. This is the cost family OpenCV's GraphCutSeamFinder (COLOR_GRAD)
// and enblend use. Max-flow is Dinic's algorithm on the 4-connected grid;
// pixels bordering territory only one side covers are hard-wired to that side.
//
// Pure typed arrays, no cv — exercised directly by the Node suite.

/** Directed-edge-list max-flow (Dinic). Integer capacities. */
class MaxFlow {
  private to: Int32Array;
  private nxt: Int32Array;
  private cap: Float64Array;
  private head: Int32Array;
  private edges = 0;
  private readonly level: Int32Array;
  private readonly iter: Int32Array;

  constructor(nodes: number, maxEdges: number) {
    this.to = new Int32Array(maxEdges * 2);
    this.nxt = new Int32Array(maxEdges * 2);
    this.cap = new Float64Array(maxEdges * 2);
    this.head = new Int32Array(nodes).fill(-1);
    this.level = new Int32Array(nodes);
    this.iter = new Int32Array(nodes);
  }

  /** Add capacity a→b of `cab` and b→a of `cba` (each is the other's reverse). */
  edge(a: number, b: number, cab: number, cba: number): void {
    this.to[this.edges] = b;
    this.nxt[this.edges] = this.head[a];
    this.cap[this.edges] = cab;
    this.head[a] = this.edges++;
    this.to[this.edges] = a;
    this.nxt[this.edges] = this.head[b];
    this.cap[this.edges] = cba;
    this.head[b] = this.edges++;
  }

  private bfs(s: number, t: number): boolean {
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

  private dfs(v: number, t: number, f: number): number {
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

  run(s: number, t: number): void {
    while (this.bfs(s, t)) {
      this.iter.set(this.head);
      for (;;) {
        const f = this.dfs(s, t, Infinity);
        if (f <= 0) break;
      }
    }
  }

  /** After run(): nodes still reachable from `s` in the residual graph. */
  sourceSide(s: number): Uint8Array {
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
}

const INF = 1e15;
const EPS_D = 0.4; // keeps zero-difference cuts from being free
// Texture discounts a cut by at most this factor. UNBOUNDED gradient
// normalization turns any strong edge (a horizon!) into a cost highway the cut
// rides for hundreds of pixels, restructuring ownership into wide slabs whose
// tint differences are worse than the seam it avoided.
const MASK_MAX = 3;
const MASK_SCALE = 96;

/** Above this many contested pixels the cut runs on a decimated grid — min-cut
 *  quality degrades gracefully with resolution, runtime does not. */
const MAX_NODES = 60000;

export interface OverlapCutInput {
  w: number;
  h: number;
  /** 1 where BOTH sides cover (the contested region to label). */
  contested: Uint8Array;
  /** 1 where the pixel must stay with the mosaic (borders mosaic-only turf). */
  sSeed: Uint8Array;
  /** 1 where the pixel must go to the new frame. */
  tSeed: Uint8Array;
  /** Photometric disagreement per pixel (any consistent scale). */
  diff: Float32Array;
  /** Local gradient energy per pixel (same scale as diff). */
  grad: Float32Array;
}

/** Label the contested region: returns 1 = new frame, 0 = mosaic. Uncontested
 *  pixels come back 0. */
export function cutOverlap(input: OverlapCutInput): Uint8Array {
  const { w, h, contested, sSeed, tSeed } = input;

  // Decimate to keep the graph tractable; labels upsample nearest afterwards.
  let ds = 1;
  let contestedCount = 0;
  for (let p = 0; p < w * h; p++) if (contested[p]) contestedCount++;
  while (contestedCount / (ds * ds) > MAX_NODES) ds++;
  const dw = Math.ceil(w / ds);
  const dh = Math.ceil(h / ds);

  // Pooled grids: contested if ANY source px contested; seeds if ANY seed;
  // diff/grad averaged over contested source pixels.
  const dContested = new Uint8Array(dw * dh);
  const dS = new Uint8Array(dw * dh);
  const dT = new Uint8Array(dw * dh);
  const dDiff = new Float32Array(dw * dh);
  const dGrad = new Float32Array(dw * dh);
  const dN = new Float32Array(dw * dh);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      const dp = ((y / ds) | 0) * dw + ((x / ds) | 0);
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

  // Node ids for contested cells.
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
      // Grid edges (right and down once each).
      for (const [nx, ny] of [
        [x + 1, y],
        [x, y + 1],
      ] as const) {
        if (nx >= dw || ny >= dh) continue;
        const nq = ny * dw + nx;
        if (id[nq] < 0) continue;
        const mask =
          1 + Math.min(dGrad[dp] + dGrad[nq], (MASK_MAX - 1) * MASK_SCALE) / MASK_SCALE;
        const c = (dDiff[dp] + dDiff[nq] + EPS_D) / mask;
        flow.edge(id[dp], id[nq], c, c);
      }
    }

  const labels = new Uint8Array(w * h);
  if (!haveS || !haveT) {
    // Degenerate containment: no boundary to cut — give the whole contested
    // region to whichever side has seeds (new frame when neither).
    const toNew = !haveS;
    if (toNew) for (let p = 0; p < w * h; p++) if (contested[p]) labels[p] = 1;
    return labels;
  }

  flow.run(S, T);
  const src = flow.sourceSide(S);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (!contested[p]) continue;
      const dp = ((y / ds) | 0) * dw + ((x / ds) | 0);
      labels[p] = id[dp] >= 0 && !src[id[dp]] ? 1 : 0;
    }
  return labels;
}
