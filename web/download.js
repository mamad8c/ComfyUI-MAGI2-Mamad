// 'Load Model' says which files are missing and fetches them: engine/download.py does the work, so it goes on when this page is closed. If nothing is missing, nothing is shown;
// other weights are under "Download weights" in the node's right-click menu. 'Refiner', 'Small Steps', 'Idea' and 'Load LoRA' do the same for their own files.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { addFiles } from "./anywhere.js";
import { here } from "./graph.js";
import { say } from "./words.js";

const LORAS = ["MAGI2HomeLoadLoRA", "MAGI2HomeLoadLoRAModel"];
const STYLE = `
.m2d { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 22%, transparent); --main: var(--primary-background, #0b8ce9);
  --field: var(--comfy-input-bg, #222); box-sizing: border-box; display: grid; gap: 7px; padding: 8px 10px 10px; border: 1px solid var(--main); border-radius: 6px; color: var(--ink);
  font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; }
.lg-node .m2d { --field: var(--component-node-widget-background, #313235); }
.m2d * { box-sizing: border-box; }
.m2d p { margin: 0; overflow-wrap: anywhere; }
.m2d b { font-size: 14px; font-weight: 600; }
.m2d .soft { color: var(--soft); }
.m2d .bad { color: color-mix(in srgb, #f44 60%, var(--ink)); }
.m2d button { font: inherit; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 5px 10px; cursor: pointer; }
.m2d button.main { background: var(--main); border-color: var(--main); color: #fff; font-size: 14px; font-weight: 600; padding: 8px; }
.m2d button:hover:not(:disabled) { filter: brightness(1.15); }
.m2d button:disabled { opacity: .55; cursor: default; }
.m2d :is(button, select, input, summary):focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }
.m2d select { font: inherit; width: 100%; height: 26px; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 0 6px; }
.m2d label { display: flex; gap: 6px; align-items: center; }
.m2d input { margin: 0; accent-color: var(--main); }
.m2d summary { cursor: pointer; color: var(--soft); }
.m2d .bar { height: 10px; border-radius: 5px; background: var(--line); overflow: hidden; }
.m2d .bar i { display: block; height: 100%; background: var(--main); }
.m2d table { width: 100%; border-spacing: 0; margin-top: 4px; }
.m2d td { padding: 2px 0; vertical-align: top; overflow-wrap: anywhere; }
.m2d td + td { padding-left: 10px; text-align: right; white-space: nowrap; }
`;

export const el = (tag, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...inside.filter(x => x != null));
  return e;
};
const link = (text, page) => el("a", { textContent: text, href: `https://mamad8c.github.io/ComfyUI-MAGI2-Mamad/${page}`, target: "_blank", rel: "noopener", style: "color:inherit;text-decoration:underline" });
const gb = bytes => bytes < .95e9 ? Math.round(bytes / 1e6) + " MB" : (bytes >= 99.5e9 ? Math.round(bytes / 1e9) : (bytes / 1e9).toFixed(1)) + " GB";
const time = s => s >= 3600 ? say`${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min left` : s >= 90 ? say`${Math.round(s / 60)} min left` : say`${Math.round(s)} s left`;
const named = c => c.fits ? `${gb(c.size)}: ${say.heard(c.says)}` : say`${gb(c.size)}: ${say.heard(c.says)} (too large)`;
let groups = 0;                                                      // every panel has buttons of its own
const nodes = graph => (graph?.nodes ?? []).flatMap(n => [n, ...(n.subgraph ? nodes(n.subgraph) : [])]);

const needsLora = n => LORAS.includes(n.comfyClass) || n.comfyClass === "MAGI2HomeQuality" && n.widgets?.find(w => w.name === "quality")?.value !== "Best";
const usesLora = name => nodes(app.rootGraph ?? app.graph).some(n => needsLora(n) && n.widgets?.some(w => String(w.value).replaceAll("\\", "/").split("/").at(-1) === name));
const LORA = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors";          // as in engine/download.py, test_download.py compares them
const NEWEST = "wan2.2_latent_upscaler_v4_mamad8.safetensors", CRISP = "wan2.2_latent_upscaler_v1_mamad8.safetensors";     // as there: the upscaler of 'Choose Quality', and what `detail` of 'Small Steps' needs beside the chosen one

/** The missing files of some kinds of nodes, and their download. name: one of EXTRAS in engine/download.py, "" for 'Load Model'. widget: the input that chooses the file. own: every node shows only the file that it chose. */
/** ComfyUI keeps its red frame around a node whose file was missing, also when it is there now, until one of its values is touched. */
function arrived() {
  for (const node of nodes(app.rootGraph ?? app.graph)) for (const w of node.has_errors ? [...node.widgets ?? []] : []) {
    const list = typeof w.options?.values === "function" ? w.options.values() : w.options?.values;
    if (!Array.isArray(list) || !list.includes(w.value)) continue;
    node.onWidgetChanged?.(w.name, w.value, w.value, w);
    node.setDirtyCanvas?.(true, true);
  }
}

class Files {
  constructor(types, name = "", widget = null, own = false) {
    Object.assign(this, { types, name, widget, own });
    this.panels = new Map();                                         // node -> its panel
    this.choice = { weights: null, where: null, lora: null };        // null: the server chooses; for the LoRA: whether the workflow uses it
    this.answer = this.asking = null;
    this.watching = this.shut = false;                               // shut: the finished download was closed, its state stays on the server
    this.open = false;                                               // from the menu, or a download was begun or seen here
    this.details = !!name;
  }

  async call(path, body) {
    try {
      const r = await api.fetchApi(`/magi2_home/${path}${this.name && `?for=${this.name}`}`, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
      return r.status === 404 ? { gone: true } : await r.json();
    } catch {
      return { gone: true };
    }
  }

  /** Whether this node chose one of the files that are missing, on their way, or just arrived. */
  chosen(node) {
    const { files, job } = this.answer;
    return this.values(node).map(v => v.startsWith("detail:") ? CRISP : v.split(/[\\/]/).at(-1)).some(file => files?.some(f => f.name === file) || !!job && !!job.files?.includes(file));
  }

  value(node) {
    if (node.subgraph) node = nodes(node.subgraph).find(n => this.types.includes(n.comfyClass)) ?? node;                    // a block: onBlock()
    const of = name => node.widgets?.find(w => w.name === name)?.value;
    if (node.comfyClass === "MAGI2HomeEntroPackMix") return ["gb", "more_bits_for", "layers"].map(name => of(name) ?? "").join("|");
    if (node.comfyClass === "MAGI2HomeQuality") return this.small(of) ? NEWEST : "";
    return String(of(this.widget) ?? "");
  }

  /** Whether 'Choose Quality' makes small steps, as recipe() in engine/preset.py. */
  small(of) {
    return of("steps") !== 1 && (of("small_steps") >= 0 ? of("small_steps") : of("quality") === "Fast" ? 6 : 0) > 0;
  }

  /** What this node chose. With `detail` it may need our crisp upscaler too: small_node.py knows it from the kind of network. */
  values(node) {
    const file = this.value(node), inner = node.subgraph ? nodes(node.subgraph).find(n => this.types.includes(n.comfyClass)) ?? node : node;
    const of = name => inner.widgets?.find(w => w.name === name)?.value;
    return inner.comfyClass !== "MAGI2HomeQuality" && of("detail") > 0 ? [file, "detail:" + file] : [file];
  }

  wish() {
    if (!this.name) return { ...this.choice, lora: this.choice.lora ?? usesLora(LORA) };
    return { weights: this.choice.weights, values: here(this.panels).flatMap(([node]) => this.values(node)) };
  }

  /** Asks what is missing. Several nodes and events at once ask only once. */
  look = () => {
    clearTimeout(this.asking);
    this.asking = setTimeout(async () => {
      if (!here(this.panels).length || app.configuringGraph) return;
      this.take(await this.call("files", this.wish()));
    }, 150);
  };

  take(a) {
    if (a.gone && !this.answer) return;
    if (a.gone || a.error) this.answer = { ...(this.answer ?? {}), starting: false, error: a.error ?? say("ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).") };
    else this.answer = a;
    if (this.answer.job?.state === "running") this.watch();
    this.draw();
  }

  /** Once a second while a download runs. */
  async watch() {
    if (this.watching) return;
    this.watching = this.open = true;
    while (true) {
      await new Promise(r => setTimeout(r, 1000));
      const a = await this.call("download");
      if (a.gone) { this.answer = { ...this.answer, away: true }; this.draw(); continue; }      // ComfyUI restarts, or the connection to it is lost
      this.answer = { ...this.answer, away: false, job: a.job };
      if (a.job?.state !== "running") break;
      this.draw();
    }
    this.watching = false;
    if (this.answer.job?.state === "done") {
      Object.assign(this.choice, { weights: null, where: null });
      await app.refreshComboInNodes?.();                             // the lists of all loaders, for the new files
      arrived();
    }
    this.look();
  }

  /** 'Load Model' also fetches what the other nodes of the workflow miss: one press for everything. */
  along() {
    return this.name ? [] : all.filter(f => f.name && here(f.panels).length && f.answer?.missing && !f.answer.offer && !f.answer.lack && !f.answer.starting && f.answer.job?.state !== "running");
  }

  begin = async () => {
    for (const other of this.along()) other.begin();
    this.answer = { ...this.answer, error: null, starting: true };
    this.draw();
    this.take(await this.call("download", this.wish()));
  };
  stop = async () => { this.answer = { ...this.answer, stopping: true }; this.draw(); await this.call("download/stop", {}); };
  /** A folder on another drive, for a full one. */
  async use(path) {
    const a = await this.call("drive", { path });
    if (a.error) return this.take(a);
    Object.assign(this.choice, { where: null });
    this.look();
  }
  set(key, value) { this.choice[key] = value; this.look(); }

  content() {
    const a = this.answer, job = a.job, { choice } = this;
    if (job?.state === "running") {
      const checking = job.checking != null, share = checking ? job.checking : job.done / job.total;
      return [
        el("b", { textContent: checking ? say("Checking") : say("Downloading") }),
        el("div", { className: "bar" }, el("i", { style: `width:${100 * share}%` })),
        el("p", { textContent: a.away ? say("ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).") : checking ? `${job.file}: ${Math.floor(100 * share)} %`
          : say`${job.done >= 9.95e9 ? Math.round(job.done / 1e9) : (job.done / 1e9).toFixed(1)} of ${gb(job.total)}` + (job.speed ? `, ${Math.round(job.speed / 1e6)} MB/s` : "") + (job.left != null ? `, ${time(job.left)}` : "") }),
        job.waiting && !a.away ? el("p", { className: "bad", textContent: say("No connection. It goes on by itself."), title: job.waiting }) : null,
        el("button", { textContent: a.stopping ? say("Stopping") : say("Stop"), disabled: !!a.stopping, onclick: this.stop }),
        el("p", { className: "soft", textContent: say("You can close this page: it goes on.") }),
      ];
    }
    const wants = a.missing || a.error, along = a.missing ? this.along() : [], need = along.reduce((n, f) => n + f.answer.need, a.need), files = [...(a.files ?? []), ...along.flatMap(f => f.answer.files)];
    if (!wants && !choice.weights && job?.state === "done") return [el("b", { textContent: this.name ? say("✓ Downloaded. Press Run.") : say("✓ All files are there. Press Run.") }), el("button", { textContent: say("Close"), onclick: this.close })];
    const begun = (a.files ?? []).reduce((n, f) => n + f.begun, 0), other = !a.missing || !this.name && a.have.includes("weights") && a.weights;
    const weights = a.weights && a.choices.length || !this.name && this.open ? el("select", { title: say("Which weights"), onchange: e => this.set("weights", e.target.value || null) },
      ...(a.weights ? [] : [el("option", { value: "", textContent: say("Choose weights"), selected: true })]),
      ...(a.choices ?? []).map(c => el("option", { value: c.key, selected: c.key === a.weights, textContent: named(c) }))) : null;
    const folder = a.weights && a.folders?.length > 1 ? el("select", { title: say("Where the weights go. Your fastest SSD is best"), onchange: e => this.set("where", Number(e.target.value)) },
      ...a.folders.map((f, i) => el("option", { value: i, selected: i === a.where, textContent: f }))) : null;
    const lora = this.name || a.have?.includes("lora") ? null : el("label", {}, el("input", { type: "checkbox", checked: this.wish().lora, onchange: e => this.set("lora", e.target.checked) }), say`LoRA for 8 instead of 16 steps, ${gb(a.lora?.size ?? 0)}`);
    const choose = [weights, a.why ? el("p", { className: a.lack ? "bad" : "soft", textContent: say.heard(a.why) }) : null,
      weights ? el("p", { className: "soft" }, say("One file of weights is enough."), " ", link(say("Which weights?"), "weights.html"), " · ", link(say("Questions"), "faq.html#files")) : null];
    const simple = !this.name && a.missing && !other && !a.lack && !!a.weights && files.length > 0;       // the usual start: one button, and the choice behind "Choose other files"
    const top = simple && !begun ? a.choices.filter(c => c.top) : [], group = `magi2_weights_${++groups}`;
    return [
      el("b", { textContent: other ? say("Download weights") : begun ? say("Download not finished") : a.offer || say("Files are missing") }),
      ...simple ? top.map(c => el("label", {}, el("input", { type: "radio", name: group, checked: c.key === a.weights, disabled: !c.fits, onchange: () => this.set("weights", c.key) }), named(c))) : choose,
      a.missing && !a.lack && need > 20e9 ? el("p", { className: "soft", textContent: say`About ${Math.max(1, Math.round(need * 8 / 1e8 / 1800)) / 2} hours at 100 Mbit/s.` }) : null,
      !this.name && !other && !a.lack && files.length > 1 ? el("p", { className: "soft", textContent: say("Download fetches them all, also those of the red nodes.") }) : null,
      folder,
      simple ? null : lora,
      job?.state === "failed" && job.error !== a.error ? el("p", { className: "bad", textContent: job.error }) : null,
      a.error ? el("p", { className: "bad", textContent: a.error }) : null,
      ...(a.lack ? a.drives ?? [] : []).map((d, i) => el("button", { className: i ? "" : "main", textContent: say`Use ${d.path} (${gb(d.free)} free)`, title: say("Makes this folder and adds it to ComfyUI's model folders. Then press Download."), onclick: () => this.use(d.path) })),
      a.lack ? el("button", { textContent: say("Check again"), onclick: this.look })
        : el("button", { className: "main", disabled: !a.missing || !!a.starting, onclick: this.begin, textContent: a.starting ? say("Starting") : !a.missing ? say("Download") : begun ? say`Continue: ${gb(need)} left` : say`Download ${gb(need)}` }),
      a.missing && !other && !a.offer && !a.starting ? el("button", { textContent: say("I have these files in another folder"), title: say("Paste their path. They stay where they are."), onclick: () => addFiles([...this.panels.keys()][0]) }) : null,
      files.length ? el("details", { open: this.details, ontoggle: e => { this.details = e.target.open; this.fit(); } }, el("summary", { textContent: simple ? say("Choose other files") : files.length > 1 ? say`${files.length} files` : say`${files.length} file` }),
        ...simple ? [el("div", { style: "display:grid;gap:7px;margin-top:7px" }, ...[...choose, lora].filter(Boolean))] : [],
        el("table", {}, ...files.map(f => el("tr", { title: f.folder }, el("td", {}, f.name, el("div", { className: "soft", textContent: say`${say.heard(f.does)}, in ${f.folder.split(/[\\/]/).slice(-2).join("/")}` })), el("td", { textContent: gb(f.size) }))))) : null,
      ...(a.left ?? []).map(f => el("p", { className: "soft", textContent: say`${f.name} in ${f.folder} holds ${gb(f.size)} of another download. Delete it if you don't need it.` })),
      !a.missing || other || a.offer ? el("button", { textContent: say("Close"), onclick: this.close }) : null,
    ];
  }

  close = () => {
    this.open = false;
    Object.assign(this.choice, { weights: null, where: null });
    if (this.answer?.job?.state !== "running") this.answer = { ...this.answer, job: null };
    this.shut = true;
    this.draw();
    this.look();
  };

  draw() {
    const a = this.answer;
    if (!a) return;
    if (this.name && all[0].answer?.missing) all[0].draw();          // its list names these files too
    if (a.job?.state === "running") this.shut = false;
    if (this.shut && a.job && a.job.state !== "running") a.job = null;
    const show = a.missing && !(a.offer && this.shut) || a.error || this.open || a.job?.state === "running";
    for (const [node, panel] of here(this.panels)) {
      try {
        panel.show(show && (!this.own || this.chosen(node)) ? this.content() : null);
      } catch (e) {
        console.warn("MAGI-2 Home: the panel for missing files failed.", e);
        node.setDirtyCanvas?.(true, true);
      }
    }
  }

  fit() { for (const panel of this.panels.values()) panel.fit(); }

  add(node) {
    const panel = new Panel(node), { panels, look } = this, { onAdded, onRemoved, getExtraMenuOptions } = node, choosers = this.name ? (node.widgets ?? []).filter(w => [this.widget, "detail", ...(node.comfyClass === "MAGI2HomeQuality" ? ["quality", "small_steps"] : []), ...(node.comfyClass === "MAGI2HomeEntroPackMix" ? ["more_bits_for", "layers"] : [])].includes(w.name)) : [];
    panels.set(node, panel);
    node.onAdded = function () { panels.set(node, panel); look(); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { panels.delete(node); return onRemoved?.apply(this, arguments); };
    if (!this.name) node.getExtraMenuOptions = (canvas, options) => {
      const result = getExtraMenuOptions?.call(node, canvas, options);
      options.push({ content: say("Download weights"), callback: () => { this.open = this.shut = true; look(); } });
      return result;
    };
    for (const chooser of choosers) {
      const { callback } = chooser;
      chooser.callback = function () { const result = callback?.apply(this, arguments); look(); return result; };
    }
    look();
  }
}

const heights = new WeakMap();                                       // node -> what fit() has to know, shared by all panels of the node

/** A panel in a node, also used by updates.js. */
export class Panel {
  constructor(node, name = "magi2_files", look = "m2d") {
    this.node = node;
    this.name = name;
    if (!heights.has(node)) {
      const high = { added: 0 }, { onSerialize } = node;
      heights.set(node, high);
      node.onSerialize = function (saved) {                          // a workflow is saved without the height of the panels: they add it again when it is opened
        const result = onSerialize?.apply(this, arguments);
        if (high.added > 0 && saved?.size) saved.size = [saved.size[0], saved.size[1] - high.added];
        return result;
      };
    }
    this.high = heights.get(node);
    this.root = el("div", { className: look });
    this.box = el("div", {}, el("style", { textContent: STYLE }), this.root);
    if (globalThis.ResizeObserver) new ResizeObserver(() => {        // ComfyUI can give the panel its full width after fit(): its text needs fewer lines then
      const { offsetHeight: now, offsetWidth: wide } = this.root;
      if (this.widget && now && now !== this.fitted && wide >= this.node.size[0] / 2) this.fit();
    }).observe(this.root);
    for (const name of ["pointerdown", "mousedown", "dblclick"]) this.box.addEventListener(name, e => { if (e.target.closest("input, select, button, summary, label, a")) e.stopPropagation(); });
  }

  tall() { return this.root.offsetHeight || 170; }                     // 170: ComfyUI has not shown it yet

  /** The node's height, and the least it needed when this panel was measured last. What else changed since, such as 'More settings', is in both. */
  was() { return [this.node.size[1], this.node.computeSize()[1] - (this.widget && this.fitted ? this.tall() - this.fitted : 0)]; }

  show(parts) {
    if (!parts && !this.widget) return;
    this.high.before ??= this.was();
    if (parts) {
      this.root.replaceChildren(...parts.filter(Boolean));
      const high = () => this.tall() + 8;
      this.widget ??= this.node.addDOMWidget(this.name, "magi2_home_files", this.box, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false });
      this.widget.serialize = false;
      if (this.node.graph === app.canvas?.graph) app.canvas?.bringToFront?.(this.node);           // it grows over the node below, as in the main workflow: else that one hides the button
    } else {
      if (this.node.subgraph) this.node.removeWidget(this.widget);   // the list of a block is made anew each time
      else {
        this.widget.onRemove?.();
        this.node.widgets.splice(this.node.widgets.indexOf(this.widget), 1);
      }
      this.box.remove();
      this.widget = null;
    }
    this.fit();
  }

  /** The node grows and shrinks with the panel, and keeps the height that the user added. */
  fit() {
    this.high.before ??= this.was();
    cancelAnimationFrame(this.high.frame);
    const measure = tries => this.high.frame = requestAnimationFrame(() => {
      if (tries && this.widget && this.root.offsetWidth < this.node.size[0] / 2) return measure(tries - 1);         // ComfyUI has not given it its width yet: its text would stand in a narrow, high column
      const [high, least] = this.high.before;
      this.high.before = null;
      if (this.node.flags?.collapsed) return;
      this.fitted = this.widget && this.tall();
      const now = this.node.computeSize()[1];
      this.high.added += now - least;
      if (now !== least || high !== this.node.size[1]) this.node.setSize([this.node.size[0], Math.max(now, high + now - least)]);
      this.node.setDirtyCanvas?.(true, true);
    });
    measure(30);
  }
}

const all = [
  new Files(["MAGI2HomeLoadModel"]),
  new Files(["MAGI2HomeRefiner"], "refiner", "refiner"),
  new Files(["MAGI2HomeSmallSteps", "MAGI2HomeQuality"], "upscaler", "upscaler", true),
  new Files(["MAGI2HomeIdea"], "writer", "writer"),
  new Files(LORAS, "lora", "lora_name", true),
  Object.assign(new Files(["MAGI2HomeEntroPackMix"], "entropack", "gb"), { details: false }),          // 42 files: folded
];
export const look = () => all.forEach(files => files.look());

/** Shows on a block (subgraph) what the nodes inside it show: blocks.js. */
export function onBlock(block) {
  for (const files of all) {
    if (!nodes(block.subgraph).some(n => files.types.includes(n.comfyClass))) offBlock(block, files);
    else if (!files.panels.has(block)) files.panels.set(block, new Panel(block, "magi2_files" + files.name));
  }
  look();
}
export function offBlock(block, ...some) {
  for (const files of some.length ? some : all) {
    files.panels.get(block)?.show(null);
    files.panels.delete(block);
  }
}

app.registerExtension({
  name: "MAGI2Home.Download",
  nodeCreated(node) {
    all.find(files => files.types.includes(node.comfyClass))?.add(node);
    if (node.comfyClass !== "MAGI2HomeSmallSteps") return;
    const { onConfigure } = node;                                    // a workflow from before there was 'upscaler' was made with pixels
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), upscaler = this.widgets?.find(w => w.name === "upscaler");
      if (upscaler && saved?.widgets_values?.length === 2) upscaler.value = "pixels";
      return result;
    };
  },
  afterConfigureGraph: look,
  refreshComboInNodes: look,
  setup() { api.addEventListener("reconnected", look); },
});
