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
  slots: { component: () => Element | null }[];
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

/** A worker that answers each run with a progress note, then an error. */
class FakeWorker {
  static made: FakeWorker[] = [];
  url: string;
  posted: { type: string; vendorUrl?: string }[] = [];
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
  postMessage(msg: { type: string; vendorUrl?: string }): void {
    this.posted.push(msg);
    const emit = (data: unknown) => {
      for (const fn of [...(this.listeners.get("message") ?? [])]) fn({ data });
    };
    setTimeout(() => {
      emit({ type: "progress", frac: 0.5, msg: "Aligning" });
      emit({ type: "error", message: "boom" });
    });
  }
  terminate(): void {
    this.terminated = true;
  }
}

function fakeHost(exif: Record<string, Record<string, unknown>> = {}) {
  const registered: Registered = { slots: [], menus: [] };
  const notices: Notice[] = [];
  const escapes: (() => void)[] = [];
  const cleanups: (() => void)[] = [];
  const settings = new Map<string, unknown>();
  const photos = ["b", "a"].map((id) => ({ id, filename: `IMG_${id}.jpg`, exif: exif[id] ?? {}, width: 40, height: 30 }));
  const component = (name: string) => {
    const c = (props: Record<string, unknown>) => ({ type: name, props, children: [] });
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
    navigation: { goTo: () => undefined },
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
      onEscape: (handler: () => void) => {
        escapes.push(handler);
        return () => void escapes.splice(escapes.indexOf(handler), 1);
      },
      Button: component("Button"),
      SegmentedControl: component("SegmentedControl"),
      Select: component("Select"),
      Toggle: component("Toggle"),
      Field: component("Field"),
      Section: component("Section"),
      ProgressBar: component("ProgressBar"),
    },
    registerSlot: (c: Registered["slots"][number]) => void registered.slots.push(c),
    registerGridMenuItem: (c: Registered["menus"][number]) => void registered.menus.push(c),
    registerKeybinding: () => undefined,
    registerSettings: () => undefined,
  };
  return { api, registered, notices, escapes, cleanups, settings };
}

/** The dialogue the slot shows now: its host's element, run once, or null. */
function dialog(host: ReturnType<typeof fakeHost>): Element | null {
  const el = host.registered.slots[0].component();
  if (!el) return null;
  return (el.type as (p: unknown) => Element)(el.props);
}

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

test("the merge dialogue closes on Escape through core's Escape order, and gives the key back when it goes", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  assert.notEqual(dialog(host), null);
  assert.equal(host.escapes.length, 1);
  host.escapes[0]();
  assert.equal(dialog(host), null);
  for (const cleanup of host.cleanups) cleanup();
  assert.equal(host.escapes.length, 0);
  await turns();
  ext.deactivate();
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
