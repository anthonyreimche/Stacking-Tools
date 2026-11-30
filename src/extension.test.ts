// The extension against a stand-in host: index.tsx and merge-dialog.tsx are
// bundled here with esbuild (as scripts/build.mjs does), since Node can't load
// TSX, and driven through what they register. The host's React is a stub that
// runs a component's effects at once; the OpenCV worker is a stub that answers
// every run with an error.

import test from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { shutterSeconds } from "./test-support/shutter-seconds.ts";

interface Element {
  type: unknown;
  props: Record<string, unknown> | null;
  children: unknown[];
}

interface Notice {
  options: { message: string; tone?: string; progress?: number | null };
  updates: { message?: string; tone?: string; progress?: number | null }[];
  closed: boolean;
}

interface Registered {
  windows: { id: string; title: string; component: () => Element | null; maximizable?: boolean }[];
  menus: { onClick: (ids: string[]) => void }[];
}

interface Extension {
  activate(api: unknown): void;
  deactivate(): void;
}

const ASSET = (path: string) => `app://bundle/__plugins__/com.safelight.stacking-tools/${path}?v=test`;

async function loadExtension(): Promise<Extension> {
  const out = await build({
    entryPoints: [fileURLToPath(new URL("./index.tsx", import.meta.url))],
    bundle: true,
    write: false,
    format: "esm",
    target: "es2022",
    jsxFactory: "h",
    jsxFragment: "React.Fragment",
  });
  const code = out.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString("base64")}`) as Promise<Extension>;
}

function createStore<T>(init: (set: (p: Partial<T> | ((s: T) => Partial<T>)) => void, get: () => T) => T) {
  let state: T;
  const set = (p: Partial<T> | ((s: T) => Partial<T>)) => {
    state = { ...state, ...(typeof p === "function" ? p(state) : p) };
  };
  state = init(set, () => state);
  const hook = <U>(select?: (s: T) => U) => (select ? select(state) : state);
  return Object.assign(hook, { getState: () => state, setState: set, subscribe: () => () => undefined });
}

interface PostedRun {
  type: string;
  vendorUrl?: string;
  opts?: { processingLongEdge: number };
}

/** A worker that answers each run with a progress note, then an error, or a
 *  merged image when `reply` is "done". */
class FakeWorker {
  static made: FakeWorker[] = [];
  static reply: "error" | "done" = "error";
  url: string;
  posted: PostedRun[] = [];
  terminated = false;
  private listeners = new Map<string, Set<(e: unknown) => void>>();
  constructor(url: string) {
    this.url = url;
    FakeWorker.made.push(this);
  }
  addEventListener(type: string, fn: (e: unknown) => void): void {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(fn);
  }
  removeEventListener(type: string, fn: (e: unknown) => void): void {
    this.listeners.get(type)?.delete(fn);
  }
  postMessage(msg: PostedRun): void {
    this.posted.push(msg);
    const emit = (data: unknown) => {
      for (const fn of [...(this.listeners.get("message") ?? [])]) fn({ data });
    };
    setTimeout(() => {
      emit({ type: "progress", frac: 0.5, msg: "Aligning" });
      if (FakeWorker.reply === "done")
        emit({ type: "done", blob: new Blob(["x"]), thumbnail: null, width: 40, height: 30, format: "jpeg" });
      else emit({ type: "error", message: "boom" });
    });
  }
  terminate(): void {
    this.terminated = true;
  }
}

/** The host's kit components, by name: they stay as elements when a test
 *  renders the extension's own components. */
const KIT = new Map<unknown, string>();

function fakeHost(exif: Record<string, Record<string, unknown>> = {}) {
  const registered: Registered = { windows: [], menus: [] };
  const openWindows = new Set<string>();
  const notices: Notice[] = [];
  const cleanups: (() => void)[] = [];
  const settings = new Map<string, unknown>();
  const photos = ["b", "a"].map((id) => ({ id, filename: `IMG_${id}.jpg`, exif: exif[id] ?? {}, width: 40, height: 30 }));
  const component = (name: string) => {
    const c = (props: Record<string, unknown>) => ({ type: name, props, children: [] });
    KIT.set(c, name);
    return c;
  };
  const react = {
    createElement: (type: unknown, props: Record<string, unknown> | null, ...children: unknown[]): Element => ({ type, props, children }),
    useState: <T>(init: T) => [init, () => undefined],
    useEffect: (fn: () => (() => void) | void) => {
      const cleanup = fn();
      if (cleanup) cleanups.push(cleanup);
    },
    Fragment: "fragment",
  };
  const api = {
    react,
    assetUrl: ASSET,
    stores: {
      create: createStore,
      useCatalogStore: createStore(() => ({ photos, selectedIds: new Set<string>(), select: () => undefined, setActivePhoto: () => undefined })),
    },
    settings: {
      get: <T>(key: string, fallback: T): T => (settings.has(key) ? (settings.get(key) as T) : fallback),
      set: (key: string, value: unknown) => void settings.set(key, value),
      onChange: () => () => undefined,
    },
    library: { shutterSeconds },
    export: {
      renderPhotos: async (list: typeof photos) => list.map((photo) => ({ photo, blob: new Blob(["x"]), width: 40, height: 30 })),
    },
    ui: {
      notify: (options: Notice["options"]) => {
        const notice: Notice = { options, updates: [], closed: false };
        notices.push(notice);
        return { update: (next: Notice["updates"][number]) => void notice.updates.push(next), close: () => void (notice.closed = true) };
      },
      Button: component("Button"),
      SegmentedControl: component("SegmentedControl"),
      Select: component("Select"),
      Toggle: component("Toggle"),
      Field: component("Field"),
      Section: component("Section"),
      ProgressBar: component("ProgressBar"),
      Badge: component("Badge"),
    },
    windows: {
      open: (id: string) => void openWindows.add(id),
      close: (id: string) => void openWindows.delete(id),
      toggle: (id: string) => void (openWindows.has(id) ? openWindows.delete(id) : openWindows.add(id)),
      isOpen: (id: string) => openWindows.has(id),
      useOpen: (id: string) => openWindows.has(id),
    },
    registerWindow: (c: Registered["windows"][number]) => void registered.windows.push(c),
    registerGridMenuItem: (c: Registered["menus"][number]) => void registered.menus.push(c),
    registerKeybinding: () => undefined,
    registerSettings: () => undefined,
  };
  return { api, registered, notices, cleanups, settings, openWindows };
}

/** Render the extension's own components in `el`, leaving kit elements as
 *  elements typed by the kit component's name. */
function expand(el: unknown): unknown {
  if (!el || typeof el !== "object") return el;
  const e = el as Element;
  if (typeof e.type === "function" && !KIT.has(e.type))
    return expand((e.type as (p: unknown) => unknown)({ ...e.props, children: e.children }));
  return { ...e, type: KIT.get(e.type) ?? e.type, children: (e.children ?? []).map(expand) };
}

/** The merge window's content as core would draw it now. */
function dialog(host: ReturnType<typeof fakeHost>): Element {
  return expand({ type: host.registered.windows[0].component, props: {}, children: [] }) as Element;
}

function findBy(el: unknown, test: (e: Element) => boolean): Element | null {
  if (!el || typeof el !== "object") return null;
  const e = el as Element;
  if (test(e)) return e;
  for (const c of e.children ?? []) {
    const hit = findBy(c, test);
    if (hit) return hit;
  }
  return null;
}

const fieldControl = (el: unknown, label: string): Element | null =>
  findBy(el, (e) => e.type === "Field" && e.props?.label === label)?.children[0] as Element | null;

function find(el: unknown, label: string): Element | null {
  if (!el || typeof el !== "object") return null;
  const e = el as Element;
  if (e.children?.includes(label)) return e;
  for (const c of e.children ?? []) {
    const hit = find(c, label);
    if (hit) return hit;
  }
  return null;
}

const turns = async (n = 5) => {
  for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0));
};

const ext = await loadExtension();
(globalThis as { Worker?: unknown }).Worker = FakeWorker;

test("merging from one photo says why in an error notice", () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a"]);
  assert.deepEqual(host.notices.map((n) => n.options), [{ message: "Select at least 2 photos to focus stack.", tone: "error" }]);
  ext.deactivate();
});

test("starts the OpenCV worker and loads OpenCV from the extension's asset URLs, and ends the worker on deactivate", async () => {
  FakeWorker.made = [];
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  await turns();
  assert.equal(FakeWorker.made.length, 1);
  assert.equal(FakeWorker.made[0].url, ASSET("dist/worker.js"));
  assert.equal(FakeWorker.made[0].posted[0].vendorUrl, ASSET("dist/vendor/opencv.js"));
  ext.deactivate();
  assert.equal(FakeWorker.made[0].terminated, true);
});

test("a shutter ladder read through Safelight preselects HDR", async () => {
  const host = fakeHost({ a: { shutterSpeed: "1/1000" }, b: { shutterSpeed: "1/60" } });
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  assert.equal(host.settings.get("mode"), "hdr");
  await turns();
  ext.deactivate();
});

const WINDOW_ID = "com.safelight.stacking-tools.merge";

test("the merge dialogue is a core window that the grid menu opens and Cancel closes", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  assert.deepEqual(
    host.registered.windows.map(({ id, title, maximizable }) => ({ id, title, maximizable })),
    [{ id: WINDOW_ID, title: "Merge preview", maximizable: true }],
  );
  host.registered.menus[0].onClick(["a", "b"]);
  assert.equal(host.openWindows.has(WINDOW_ID), true);
  (find(dialog(host), "Cancel")!.props?.onClick as () => void)();
  assert.equal(host.openWindows.has(WINDOW_ID), false);
  await turns();
  ext.deactivate();
});

test("the merge dialogue has no click-anywhere dismissal of its own", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  const isTag = (e: Element) => typeof e.type === "string" && /^[a-z]/.test(e.type);
  assert.equal(findBy(dialog(host), (e) => isTag(e) && !!e.props?.onClick), null);
  await turns();
  ext.deactivate();
});

test("closing the window drops the preview and frees its image, but a remount while it stays open keeps it", async () => {
  FakeWorker.reply = "done";
  const revoked: string[] = [];
  const revoke = URL.revokeObjectURL;
  URL.revokeObjectURL = (url: string) => void revoked.push(url);
  try {
    const host = fakeHost();
    ext.activate(host.api);
    host.registered.menus[0].onClick(["a", "b"]);
    await turns(10);
    const img = () => findBy(dialog(host), (e) => e.type === "img");
    const src = img()?.props?.src;
    assert.equal(typeof src, "string");

    for (const cleanup of host.cleanups.splice(0)) cleanup();
    assert.equal(img()?.props?.src, src);
    assert.deepEqual(revoked, []);

    host.api.windows.close(WINDOW_ID);
    for (const cleanup of host.cleanups.splice(0)) cleanup();
    assert.equal(img(), null);
    assert.deepEqual(revoked, [src]);
    ext.deactivate();
  } finally {
    URL.revokeObjectURL = revoke;
    FakeWorker.reply = "error";
  }
});

test("a failed preview shows only its error, and the Merge tooltip says the full run can still succeed", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  await turns(10);
  const el = dialog(host);
  const error = find(el, "boom");
  assert.ok(error);
  assert.equal((error.props?.style as Record<string, unknown>).color, "var(--color-label-red)");
  assert.equal(findBy(el, (e) => e.children.some((c) => typeof c === "string" && c.includes("still merge"))), null);
  assert.match(String(find(el, "Merge")!.props?.title), /can succeed where the preview failed/);
  await turns();
  ext.deactivate();
});

test("the photo count heads the selection strip, whose tooltip gives the merge order", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  const el = dialog(host);
  assert.ok(findBy(el, (e) => e.type === "Section" && e.props?.title === "2 photos"));
  assert.ok(findBy(el, (e) => e.props?.title === "Merged in filename order"));
  await turns();
  ext.deactivate();
});

test("option explanations ride on the controls as tooltips, not on wrappers", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.settings.set("mode", "pano");
  host.registered.menus[0].onClick(["a", "b"]);
  let el = dialog(host);
  assert.match(String(fieldControl(el, "Working resolution")?.props?.title), /size the full merge runs at/);
  assert.match(String(fieldControl(el, "Projection")?.props?.title), /^Cylindrical for a swept row/);
  assert.match(String(fieldControl(el, "Feature matching")?.props?.title), /^How many alignment features/);
  for (const label of ["Working resolution", "Projection", "Feature matching"])
    assert.equal(findBy(el, (e) => e.type === "div" && !!e.props?.title && !!findBy(e, (f) => f.props?.label === label)), null);

  host.settings.set("mode", "hdr");
  el = dialog(host);
  const deghost = fieldControl(el, "Deghost")!.props?.options as { value: string; title?: string }[];
  assert.ok(deghost.every((o) => o.title));
  await turns();
  ext.deactivate();
});

test("the full merge starts on a fresh OpenCV worker, so the preview's use of the 1 GB heap can't starve it", async () => {
  FakeWorker.made = [];
  FakeWorker.reply = "done";
  try {
    const host = fakeHost();
    ext.activate(host.api);
    host.registered.menus[0].onClick(["a", "b"]);
    await turns(10);
    assert.equal(FakeWorker.made.length, 1);
    const [preview] = FakeWorker.made;
    assert.equal(preview.posted.length, 1);

    (find(dialog(host), "Merge")!.props?.onClick as () => void)();
    await turns(10);
    assert.equal(preview.terminated, true);
    assert.equal(preview.posted.length, 1);
    assert.equal(FakeWorker.made.length, 2);
    assert.equal(FakeWorker.made[1].posted[0].opts?.processingLongEdge, 4000);
    ext.deactivate();
  } finally {
    FakeWorker.reply = "error";
  }
});

test("a run shows its progress in one notice, then takes it down for the result", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  const merge = find(dialog(host), "Merge");
  assert.ok(merge);
  (merge.props?.onClick as () => void)();
  await turns(10);
  const [progress, result] = host.notices;
  assert.deepEqual(progress.options, { message: "Focus stack — Preparing…", progress: 0 });
  assert.ok(progress.updates.some((u) => u.message === "Focus stack — Aligning" && u.progress === 0.5));
  assert.equal(progress.closed, true);
  assert.deepEqual(result.options, { message: "Focus stack failed: boom", tone: "error" });
  assert.equal(host.notices.length, 2);
  ext.deactivate();
});
