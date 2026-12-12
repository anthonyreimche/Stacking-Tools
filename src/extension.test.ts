// The extension against a stand-in host: index.tsx and merge-dialog.tsx are
// bundled here with esbuild (as scripts/build.mjs does), since Node can't load
// TSX, and driven through what they register. The host's React is a stub that
// runs a component's effects at once; the OpenCV worker is a stub that answers
// every run with an error.

import test from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { readFileSync } from "node:fs";
import { build } from "esbuild";
import { readdirSync } from "node:fs";
import { MESSAGES, say, setTemplates, setTranslation } from "./messages.ts";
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

interface SettingsField {
  key: string;
  label: string;
  hint?: string;
  options?: { value: string; label: string }[];
}

interface Registered {
  windows: { id: string; title: string; component: () => Element | null; maximizable?: boolean }[];
  menus: { label: (ids: string[]) => string; onClick: (ids: string[]) => void }[];
  settings: { title?: string; fields: SettingsField[] }[];
  keybindings: { label: string }[];
}

/** A locale file's message: text, or plural forms picked by `count`. */
type Message = string | Readonly<{ other: string } & Partial<Record<string, string>>>;

const LOCALES = fileURLToPath(new URL("../locales/", import.meta.url));
const locale = (code: string): Record<string, Message> => JSON.parse(readFileSync(`${LOCALES}${code}.json`, "utf8"));

/** Fills `{name}` placeholders and picks a plural form the way core does. */
function format(message: Message, values: Readonly<Record<string, string | number>> | undefined, language: string): string {
  const count = values?.count;
  const text =
    typeof message === "string"
      ? message
      : typeof count === "number"
        ? (message[`=${count}`] ?? message[new Intl.PluralRules(language).select(count)] ?? message.other)
        : message.other;
  return text.replace(/\{(\w+)\}/g, (token, name: string) => (values?.[name] === undefined ? token : String(values[name])));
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
  messages?: Record<string, string>;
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

/** `messages` is the locale file of `language`; a key it lacks falls back to
 *  en.json, then to the key. */
function fakeHost(
  exif: Record<string, Record<string, unknown>> = {},
  ids = ["b", "a"],
  unrenderable: string[] = [],
  { language = "en", messages = {} }: { language?: string; messages?: Readonly<Record<string, Message>> } = {},
) {
  const registered: Registered = { windows: [], menus: [], settings: [], keybindings: [] };
  const english = locale("en");
  const asked = new Set<string>();
  const t = (key: string, values?: Readonly<Record<string, string | number>>): string => {
    asked.add(key);
    return format(messages[key] ?? english[key] ?? key, values, language);
  };
  const openWindows = new Set<string>();
  const notices: Notice[] = [];
  const cleanups: (() => void)[] = [];
  let rerenders = 0;
  const settings = new Map<string, unknown>();
  const photos = ids.map((id) => ({ id, filename: `IMG_${id}.jpg`, exif: exif[id] ?? {}, width: 40, height: 30 }));
  const component = (name: string) => {
    const c = (props: Record<string, unknown>) => ({ type: name, props, children: [] });
    KIT.set(c, name);
    return c;
  };
  const react = {
    createElement: (type: unknown, props: Record<string, unknown> | null, ...children: unknown[]): Element => ({ type, props, children }),
    useState: <T>(init: T) => [init, () => void rerenders++],
    useEffect: (fn: () => (() => void) | void) => {
      const cleanup = fn();
      if (cleanup) cleanups.push(cleanup);
    },
    Fragment: "fragment",
  };
  const api = {
    react,
    assetUrl: ASSET,
    i18n: { t, useT: () => t, language: () => language, useLanguage: () => language, onChange: () => () => undefined },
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
      renderPhotos: async (list: typeof photos) =>
        list.map((photo) => ({ photo, blob: unrenderable.includes(photo.id) ? null : new Blob(["x"]), width: 40, height: 30 })),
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
      Text: component("Text"),
      Callout: component("Callout"),
      Stack: component("Stack"),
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
    registerKeybinding: (c: Registered["keybindings"][number]) => void registered.keybindings.push(c),
    registerSettings: (c: Registered["settings"][number]) => void registered.settings.push(c),
  };
  return { api, registered, notices, cleanups, settings, openWindows, asked, rerenders: () => rerenders };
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

test("the grid menu item counts photos in the singular and plural", () => {
  const host = fakeHost();
  ext.activate(host.api);
  const { label } = host.registered.menus[0];
  assert.equal(label(["a"]), "Merge 1 photo…");
  assert.equal(label(["a", "b"]), "Merge 2 photos…");
  ext.deactivate();
});

test("merging from one photo says why in an error notice", () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a"]);
  assert.deepEqual(host.notices.map((n) => n.options), [{ message: "Select at least 2 photos for the focus stack.", tone: "error" }]);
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
  assert.equal(error.type, "Text");
  assert.equal(error.props?.tone, "danger");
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

test("each toggle's explanation is its field's own tooltip, not a wrapper's", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  const toggleTips: [string, string, RegExp][] = [
    ["focus", "Auto-align frames", /^Register each slice/],
    ["hdr", "Auto-align frames", /^Align handheld brackets/],
    ["pano", "Straighten horizon", /^Level the camera track/],
    ["pano", "Deghost", /^Give every pixel to a single frame/],
  ];
  host.registered.menus[0].onClick(["a", "b"]);
  for (const [mode, label, tip] of toggleTips) {
    host.settings.set("mode", mode);
    const el = dialog(host);
    const field = findBy(el, (e) => e.type === "Field" && e.props?.label === label);
    assert.match(String(field?.props?.title), tip, `${mode} ${label}`);
    assert.equal(findBy(el, (e) => e.type === "div" && !!e.props?.title && !!findBy(e, (f) => f.props?.label === label)), null);
  }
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

/** Every element in `el` whose inline style sets a font size. */
function fixedFontSizes(el: unknown): Element[] {
  const hits: Element[] = [];
  findBy(el, (e) => {
    if ((e.props?.style as Record<string, unknown> | undefined)?.fontSize != null) hits.push(e);
    return false;
  });
  return hits;
}

const textHolder = (el: unknown, text: string) =>
  findBy(el, (e) => (e.type === "Text" || e.type === "Callout") && !!findBy(e, (c) => c.children.some((t) => typeof t === "string" && t.includes(text))));

test("the dialogue's own messages are kit text that grows with Larger text, never a fixed inline size", async () => {
  const host = fakeHost({}, ["b", "a", "c"], ["c"]);
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b", "c"]);
  let busy: Element | null = null;
  for (let i = 0; i < 10 && !busy; i++) {
    await turns(1);
    const el = dialog(host);
    if (findBy(el, (e) => e.type === "ProgressBar")) busy = el;
  }
  assert.ok(busy, "the preview overlay showed its progress");
  const busyMsg = findBy(busy, (e) => e.type === "Text" && e.children.some((c) => typeof c === "string" && c.endsWith("…")));
  assert.ok(busyMsg, "the progress message is kit Text");
  assert.deepEqual(fixedFontSizes(busy), []);

  await turns(10);
  let el = dialog(host);
  assert.ok(textHolder(el, "boom"), "the preview error is kit text");
  assert.ok(textHolder(el, "could not render IMG_c.jpg"), "the source note is kit text");
  assert.deepEqual(fixedFontSizes(el), []);

  (find(el, "Merge")!.props?.onClick as () => void)();
  host.registered.menus[0].onClick(["a", "b", "c"]);
  el = dialog(host);
  assert.ok(textHolder(el, "Another merge is still running"), "the busy line is kit text");
  assert.deepEqual(fixedFontSizes(el), []);
  await turns(10);
  ext.deactivate();
});

test("the Merge tooltip names the mode as the mode's label does", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  for (const [mode, title] of [["focus", "focus stack"], ["hdr", "HDR merge"], ["pano", "panorama"]]) {
    host.settings.set("mode", mode);
    assert.equal(find(dialog(host), "Merge")!.props?.title, `Run the full-resolution ${title}`);
  }
  await turns();
  ext.deactivate();
});

test("feature matching is a panorama option in the window, in Preferences and in the README", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  const pref = host.registered.settings[0].fields.find((f) => f.key === "featureDensity")!;
  assert.equal(pref.label, "Panorama: feature matching");
  for (const mode of ["focus", "hdr"]) {
    host.settings.set("mode", mode);
    host.registered.menus[0].onClick(["a", "b"]);
    assert.equal(findBy(dialog(host), (e) => e.type === "Field" && e.props?.label === "Feature matching"), null, mode);
  }
  host.settings.set("mode", "pano");
  const control = fieldControl(dialog(host), "Feature matching")!;
  assert.deepEqual(pref.options, control.props?.options);

  const readme = readFileSync(fileURLToPath(new URL("../README.md", import.meta.url)), "utf8");
  assert.match(readme, /^\| Panorama \| Feature matching \|/m);
  assert.doesNotMatch(readme, /^\| All \| Feature matching \|/m);
  await turns();
  ext.deactivate();
});

test("the README names the HDR deghost levels as the window does", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.settings.set("mode", "hdr");
  host.registered.menus[0].onClick(["a", "b"]);
  const labels = (fieldControl(dialog(host), "Deghost")!.props?.options as { label: string }[]).map((o) => o.label);
  const readme = readFileSync(fileURLToPath(new URL("../README.md", import.meta.url)), "utf8");
  assert.ok(readme.includes(`| HDR | Deghost | ${labels.join(" / ")} `), labels.join(" / "));
  await turns();
  ext.deactivate();
});

test("nothing in the sidebar's scroll shrinks below its own height, so the mode switch stays clickable when the options run long", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.settings.set("mode", "pano");
  host.registered.menus[0].onClick(["a", "b"]);
  const scroll = findBy(dialog(host), (e) => (e.props?.style as Record<string, unknown> | undefined)?.overflowY === "auto");
  assert.ok(scroll && findBy(scroll, (e) => e.type === "SegmentedControl"), "the mode switch sits in the scrolling sidebar");
  const style = scroll.props?.style as Record<string, unknown>;
  const shrinkable = style.display === "flex"
    ? (scroll.children.filter(Boolean) as Element[]).filter((c) => (c.props?.style as Record<string, unknown> | undefined)?.flexShrink !== 0)
    : [];
  assert.deepEqual(shrinkable.map((c) => c.type), []);
  await turns();
  ext.deactivate();
});

test("the busy line and the disabled Merge clear as soon as the other merge ends, without touching an option", async () => {
  const host = fakeHost();
  ext.activate(host.api);
  host.registered.menus[0].onClick(["a", "b"]);
  await turns(10);
  (find(dialog(host), "Merge")!.props?.onClick as () => void)();
  host.registered.menus[0].onClick(["a", "b"]);
  let el = dialog(host);
  assert.ok(textHolder(el, "Another merge is still running"));
  assert.equal(find(el, "Merge")!.props?.disabled, true);
  const before = host.rerenders();
  await turns(10);
  assert.ok(host.rerenders() > before, "the open dialogue redraws when the run ends");
  el = dialog(host);
  assert.equal(textHolder(el, "Another merge is still running"), null);
  assert.equal(find(el, "Merge")!.props?.disabled, false);
  ext.deactivate();
});

// ── Languages (Safelight 3.2.11) ─────────────────────────────────────────────
// The text is keyed by the English. The window reads it through api.i18n; what
// the extension registers (the window's title, the grid menu item, the
// shortcut, Preferences ▸ Stacking Tools) Safelight translates under the same
// keys; notices, progress and a merge's errors go through messages.ts, whose
// list each run brings to the worker. Every locale file translates every key
// it shows; en.json holds only the English plural forms. A number with its unit
// ("4000 px") reads the same in every language, so no file lists it.

const manifest = JSON.parse(readFileSync(new URL("../safelight.json", import.meta.url), "utf8")) as {
  name: string;
  minAppVersion: string;
  languages: { available: string[] };
};
const NUMBER_WITH_UNIT = /^\d+ px$/;
const forms = (message: Message): string[] =>
  typeof message === "string" ? [message] : Object.values(message).filter((form): form is string => form !== undefined);
const placeholders = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();

/** The extension's own source files, by name. */
function sources(): Map<string, string> {
  const dir = fileURLToPath(new URL(".", import.meta.url));
  const files = readdirSync(dir).filter((f) => /\.tsx?$/.test(f) && !/\.test\.ts$|\.d\.ts$/.test(f));
  return new Map(files.map((f) => [f, readFileSync(`${dir}${f}`, "utf8")]));
}

/** Every key the extension shows: what it registers, the window in each mode
 *  and state, the text its components ask for by name, and messages.ts. */
async function shownKeys(): Promise<Set<string>> {
  const keys = new Set<string>([manifest.name, ...MESSAGES]);
  for (const code of sources().values()) for (const m of code.matchAll(/\bt\(\s*"((?:[^"\\]|\\.)*)"/g)) keys.add(JSON.parse(`"${m[1]}"`));

  const ids = Array.from({ length: 14 }, (_, i) => `p${i}`);
  const host = fakeHost({}, ids);
  ext.activate(host.api);
  for (const w of host.registered.windows) keys.add(w.title);
  for (const k of host.registered.keybindings) keys.add(k.label);
  for (const s of host.registered.settings) {
    if (s.title) keys.add(s.title);
    for (const f of s.fields) {
      keys.add(f.label);
      if (f.hint) keys.add(f.hint);
      for (const o of f.options ?? []) keys.add(o.label);
    }
  }
  host.registered.menus[0].label(["p0"]);
  host.registered.menus[0].onClick(ids);
  const views: [string, string][][] = [
    [["mode", "focus"]],
    [["mode", "hdr"], ["hdrMethod", "radiance"]],
    [["mode", "pano"], ["panoProjection", "planar"]],
  ];
  for (const view of views) {
    for (const [key, value] of view) host.settings.set(key, value);
    dialog(host);
  }
  await turns(10);
  dialog(host);
  for (const k of host.asked) keys.add(k);
  ext.deactivate();
  return new Set([...keys].filter((k) => !NUMBER_WITH_UNIT.test(k)));
}

test("the manifest declares the languages it ships, and needs the Safelight that reads them", () => {
  const files = readdirSync(LOCALES).map((f) => f.replace(/\.json$/, "")).sort();
  assert.deepEqual([...manifest.languages.available].sort(), files);
  assert.equal(manifest.minAppVersion, "3.2.11");
});

test("every locale file translates every key the extension shows, with the same placeholders", async () => {
  const keys = [...(await shownKeys())].sort();
  for (const code of manifest.languages.available.filter((c) => c !== "en")) {
    const table = locale(code);
    assert.deepEqual(keys.filter((k) => !(k in table)), [], `${code} is missing`);
    assert.deepEqual(Object.keys(table).filter((k) => !keys.includes(k)), [], `${code} has unused`);
    for (const k of keys) for (const form of forms(table[k])) assert.deepEqual(placeholders(form), placeholders(k), `${code} ${k}`);
  }
});

test("English has only the plural forms of keys the extension shows", async () => {
  const keys = await shownKeys();
  for (const [k, message] of Object.entries(locale("en"))) {
    assert.ok(keys.has(k), k);
    assert.equal(typeof message, "object", k);
    for (const form of forms(message)) assert.deepEqual(placeholders(form), placeholders(k), k);
  }
});

test("every message the extension says outside its components is in messages.ts's list, which runs bring to the worker", () => {
  const listed = new Set(MESSAGES);
  for (const [file, code] of sources()) {
    for (const m of code.matchAll(/(?<!function )\bsay\(\s*("(?:[^"\\]|\\.)*"|[^,)\s]+)/g)) {
      const arg = m[1].trim();
      if (/^MODE_TEXT\[\w+\]\.\w+$/.test(arg)) continue;
      assert.ok(arg.startsWith('"'), `${file}: say(${arg}) needs a key from messages.ts, written out`);
      assert.ok(listed.has(JSON.parse(arg)), `${file}: ${arg} is not in MESSAGES`);
    }
  }
});

test("the window, its notices and the worker's messages follow the language in use", async () => {
  const fr = locale("fr");
  FakeWorker.made = [];
  const host = fakeHost({}, ["b", "a"], [], { language: "fr", messages: fr });
  ext.activate(host.api);
  assert.equal(host.registered.menus[0].label(["a"]), "Fusionner 1 photo…");
  host.registered.menus[0].onClick(["a", "b"]);
  const el = dialog(host);
  assert.ok(find(el, String(fr.Cancel)) && find(el, String(fr.Merge)));
  assert.equal(find(el, "Cancel"), null);
  assert.ok(findBy(el, (e) => e.type === "Section" && e.props?.title === "2 photos"));
  assert.ok(fieldControl(el, String(fr["Auto-align frames"])));
  await turns(10);
  assert.equal(FakeWorker.made[0].posted[0].messages?.["Decoding sources…"], fr["Decoding sources…"]);

  (find(dialog(host), String(fr.Merge))!.props?.onClick as () => void)();
  await turns(10);
  const [progress, result] = host.notices;
  assert.deepEqual(progress.options, { message: "Empilement de mise au point — Préparation…", progress: 0 });
  assert.deepEqual(result.options, { message: "Échec de l'empilement de mise au point : boom", tone: "error" });
  ext.deactivate();
});

test("in the worker, a run's templates translate the steps and errors", () => {
  const fr = locale("fr");
  const templates = Object.fromEntries(MESSAGES.map((k) => [k, String(fr[k])]));
  try {
    setTemplates(templates);
    assert.equal(say("Matching {done}/{total}", { done: 1, total: 3 }), "Correspondance 1/3");
    setTranslation(null);
    assert.equal(say("Matching {done}/{total}", { done: 1, total: 3 }), "Matching 1/3");
  } finally {
    setTranslation(null);
  }
});
