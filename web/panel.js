// What the time estimate looks like. It knows nothing about ComfyUI: draw(answer, state) shows, on.* tells what the user did.
import { say } from "./words.js";

const STYLE = `
.m2e { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 18%, transparent);
  --rest: color-mix(in srgb, var(--ink) 50%, transparent); --main: color-mix(in srgb, var(--primary-background, #0b8ce9) 80%, var(--ink)); --field: var(--comfy-input-bg, #222);
  box-sizing: border-box; container-type: inline-size; overflow-wrap: anywhere; padding: 4px 6px 6px; color: var(--ink); font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; user-select: text; }
.lg-node .m2e { --field: var(--component-node-widget-background, #313235); }
.m2e * { box-sizing: border-box; }
.m2e [hidden] { display: none !important; }
.m2e p { margin: 0; }
.m2e .top { display: flex; align-items: baseline; flex-wrap: wrap; column-gap: 8px; }
.m2e .time { font-size: 28px; line-height: 1.2; font-weight: 600; letter-spacing: -.01em; }
.m2e .unit { font-size: 14px; }
.m2e .soft { color: var(--soft); }
.m2e .bar { display: flex; gap: 2px; height: 10px; margin: 8px 0 6px; }
.m2e .bar i { display: block; min-width: 3px; background: var(--rest); }
.m2e .bar i:first-child { border-radius: 3px 0 0 3px; }
.m2e .bar i:last-child { border-radius: 0 3px 3px 0; }
.m2e .bar i.steps, .m2e .parts i.steps { background: var(--main); }
.m2e.new > * { display: none; } .m2e.new::before { content: attr(data-wait); opacity: .7; }
.m2e .parts { display: flex; flex-wrap: wrap; gap: 2px 14px; margin: 0; padding: 0; list-style: none; }
.m2e .parts i { display: inline-block; width: 8px; height: 8px; margin-right: 5px; border-radius: 2px; background: var(--rest); }
.m2e .why { margin-top: 8px; }
.m2e .fit { margin-top: 6px; }
.m2e .hint { flex-wrap: wrap; justify-content: space-between; margin-bottom: 8px; padding: 6px 8px; border: 1px solid var(--main); border-radius: 4px; }
.m2e .hint button { flex: none; border-color: var(--main); font-weight: 600; padding: 4px 10px; }
.m2e h4 { margin: 0; font-size: 12px; font-weight: 600; }
.m2e section { margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--line); }
.m2e .head { display: flex; align-items: center; gap: 8px; min-height: 24px; }
.m2e .head .soft { flex: 1; min-width: 0; }
.m2e .head .right { text-align: right; padding-right: 9px; }
.m2e button { font: inherit; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 2px 8px; cursor: pointer; }
.m2e button:hover:not(:disabled) { border-color: var(--ink); }
.m2e button:disabled { cursor: default; color: var(--soft); }
.m2e button:focus-visible, .m2e input:focus-visible, .m2e select:focus-visible, .m2e summary:focus-visible { outline: 2px solid var(--main); outline-offset: 1px; }
.m2e .sweep div.all { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 4px; }
.m2e .sweep button { padding: 4px 2px; text-align: center; line-height: 1.35; }
.m2e .sweep b, .m2e .sweep small { display: block; }
.m2e .sweep b { font-weight: 600; }
.m2e .sweep small { font-size: 11px; color: var(--soft); min-height: 15px; }
.m2e .sweep button[aria-pressed=true] { border-color: var(--main); box-shadow: inset 0 -3px var(--main); }
.m2e .each table { width: 100%; border-spacing: 0; margin-top: 2px; }
.m2e .each td { padding: 3px 0; vertical-align: top; }
.m2e .each td + td { padding-left: 12px; text-align: right; white-space: nowrap; }
.m2e .each .name { padding: 0; background: none; border: 0; text-align: left; }
.m2e .faster button { display: flex; width: 100%; justify-content: space-between; gap: 12px; margin-top: 4px; padding: 4px 8px; text-align: left; }
.m2e .faster button b { font-weight: 600; white-space: nowrap; }
.m2e .faster button[aria-pressed=true] { border-color: var(--main); box-shadow: inset 3px 0 var(--main); }
.m2e .faster .nothing { display: flex; justify-content: space-between; gap: 12px; padding: 4px 8px 0; }
.m2e .faster .best { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px; }
.m2e .faster .best button { display: block; width: auto; flex: none; margin: 0; }
.m2e .faster .best p { flex: 1 1 150px; min-width: 0; }
.m2e .row { display: grid; grid-template-columns: 1fr auto 84px; align-items: center; gap: 8px; min-height: 26px; }
.m2e .row .in { display: flex; align-items: center; justify-content: flex-end; gap: 5px; }
.m2e .row .in span { min-width: 28px; color: var(--soft); }
.m2e input, .m2e select { font: inherit; height: 22px; color: var(--ink); background: var(--field); border: 1px solid transparent; border-radius: 4px; padding: 0 6px; }
.m2e input { width: 58px; text-align: right; }
.m2e input:hover, .m2e select:hover { border-color: var(--line); }
.m2e select { max-width: 170px; }
.m2e .typed input, .m2e .typed select { border-color: var(--main); }
.m2e .whatif { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px; padding: 6px 8px; border: 1px solid var(--main); border-radius: 4px; }
.m2e .whatif p { flex: 1 1 130px; min-width: 0; }
.m2e .whatif button { flex: none; }
.m2e .which { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
.m2e .which .name { padding: 0 2px; background: none; border: 0; text-decoration: underline; text-decoration-color: var(--rest); text-underline-offset: 3px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.m2e .which select { flex: 1; max-width: none; min-width: 0; }
.m2e summary { cursor: pointer; min-height: 24px; display: flex; align-items: center; gap: 6px; }
.m2e summary::before { content: ""; border: 4px solid transparent; border-left-color: var(--soft); border-right-width: 0; flex: none; }
.m2e details[open] > summary::before { transform: rotate(90deg); }
.m2e summary h4 { flex: none; }
.m2e summary .soft { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.m2e dl { display: grid; grid-template-columns: minmax(40%, 1fr) auto; gap: 2px 12px; margin: 4px 0 0; }
.m2e dt { color: var(--soft); }
.m2e dd { margin: 0; text-align: right; overflow-wrap: anywhere; }
.m2e .advisor { overflow-wrap: anywhere; }
.m2e .advisor a { color: inherit; text-decoration: underline; }
.m2e .advisor p + p { margin-top: 4px; }
.m2e .advisor .head { margin-top: 6px; flex-wrap: wrap; }
.m2e .advisor .rows { max-height: 220px; overflow-y: auto; }
.m2e .advisor summary .soft { white-space: normal; }
.m2e .checks { margin: 6px 0 10px; }
.m2e .checks button { padding: 4px 8px; }
.m2e .checks .head + p { margin-top: 3px; }
.m2e .checks .head + p + .head { margin-top: 10px; }
.m2e .advisor .plan { white-space: pre-line; }
.m2e .advisor .action { font-weight: 600; color: var(--ink); }
@container (max-width: 350px) {
  .m2e .row { grid-template-columns: minmax(0, 1fr) auto; gap: 2px 6px; margin-top: 5px; }
  .m2e .row > .soft { grid-column: 1 / -1; text-align: right; }
  .m2e .row .in span:empty { display: none; }
  .m2e .row select { max-width: 145px; }
  .m2e .sweep div.all { grid-template-columns: repeat(2, 1fr); }
}
`;

/** 402 -> "6 min 42 s". An estimate is rounded to what it can know: 6 min 40 s. */
export function time(s, estimate = false) {
  if (!Number.isFinite(s)) return "";
  if (estimate) s = s < 60 ? s : s < 180 ? 5 * Math.round(s / 5) : s < 3600 ? 10 * Math.round(s / 10) : 60 * Math.round(s / 60);
  s = s > 0 && s < 1 ? 1 : Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), rest = s % 60;
  if (h) return m ? say`${h} h ${m} min` : say`${h} h`;
  return !m ? say`${rest} s` : rest ? say`${m} min ${rest} s` : say`${m} min`;
}

/** 380, 860 -> "6 to 15 min": for a time that is hardly known. */
function between(low, high) {
  if (high < 120) return say`${Math.floor(low / 5) * 5 || 1} to ${Math.ceil(high / 5) * 5} s`;
  return low >= 60 && high < 5400 ? say`${Math.floor(low / 60)} to ${Math.ceil(high / 60)} min` : say`${time(low, true)} to ${time(high, true)}`;
}

/** 410 -> "7 min", 160 -> "2.5 min": beside such a time. */
const coarse = s => s < 120 ? say`${Math.ceil(s / 10) * 10} s` : s < 3600 ? say`${s < 300 ? Math.round(s / 30) / 2 : Math.round(s / 60)} min` : say`${Math.round(s / 360) / 10} h`;

/** The time as one says it, the same on the sampler and in the panel. n: how many clips it stands for. */
export const spoken = (r, n = 1) => r.exact === false && r.low_s != null ? between(r.low_s * n, r.high_s * n) : say`about ${time(r.per_clip_s * n, true)}`;

const round = (x, n = 1) => String(Number(Number(x).toFixed(n)));

/** { seconds: 12, clips: 1 } -> "12 s": what a button offers. */
export const said = c => [c.width && `${c.width} × ${c.height}`, c.seconds && say`${round(c.seconds)} s`, c.clips === 1 && !c.width && !c.seconds && say("one clip at a time")].filter(Boolean).join(", ");

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...children.filter(c => c != null));
  return e;
}

// key, label, unit after the field, kind of value, tooltip
const CLIP = [
  ["size", say("Size"), "", null, say("Width and height, in steps of 16.")],
  ["seconds", say("Length"), say("s"), "number", say("0: one still picture.")],
  ["fps", say("Frames per second"), "", "number", say("The model was made for 12.5 and 25.")],
  ["steps", say("Steps"), "", "number", say("The model is made for 16.")],
  ["bits", say("Bits per weight"), "", "text", say("More: cleaner details, slower. fast: 1.4, balanced: 1.58, best: 2.25, full: 4.")],
  ["clips", say("Clips at once"), "", "number", say("More at once: longer until the first is done, less time per clip.")],
];
const PC = [
  ["card", say("Card"), "", [], say("Choose another card to see its time.")],
  ["card_free_gb", say("Free card memory"), "GB", "number", say("What other programs leave free.")],
  ["ram_free_gb", say("Free RAM"), "GB", "number", say("The more, the less is read again from the SSD in every step.")],
  ["ssd_gb_s", "SSD", "GB/s", "number", say("How fast the SSD with the weights reads.")],
];
const FROM = { read: say("read now"), measured: say("measured"), typed: say("typed"), guessed: say("assumed"), learned: say("from your clips") };
const PARTS = { load: say("Loading"), text: say("Prompt"), check: say("First-time test"), decode: say("Decoding and saving") };
const partName = p => p.label ? say.heard(p.label) : PARTS[p.key] ?? say.heard(p.name);          // "8 steps"
const STATE = { ready: say("installed"), alternative: say("installed alternative available"), missing: say("missing"), incomplete: say("incomplete"), unverified: say("unverified") };

function fileRow({ role, state, optional, name, note, gb, url }) {
  const label = STATE[state] ?? state;
  const size = gb == null ? "" : gb < 1 ? ` · ${round(gb * 1000, 0)} MB` : ` · ${round(gb)} GB`;
  const download = state !== "ready" && /^https:\/\/huggingface\.co\/[\w.-]+\/[\w.-]+\/resolve\/[\w./-]+$/.test(url) && !url.includes("..");
  return el("p", {}, el("b", { textContent: role }), ` · ${optional ? say`${label} (optional)` : label}${size}`,
    el("br"), name, download ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer", textContent: ` ${say("Download")}` }) : null,
    note ? el("br") : null, note);
}

function stepText({ first, last, pass, width, height, bits, loras, attention }) {
  const range = first === last ? say`Step ${first}` : say`Steps ${first}–${last}`;
  const adapters = loras.length ? `LoRA ${loras.join(", ")}` : say("no LoRA");
  return say`${pass ? say`${range}, pass ${pass}` : range} · ${width}×${height}, ${bits.join(" / ")} bits, ${adapters}, ${attention} attention`;
}

export class Panel {
  /** on: { change(part, key, value), back(), apply(), best(), unbest(), measure(), test(), cancel(), pick(id), point(id), open(part, isOpen), grown() } */
  constructor(on) {
    this.on = on;
    this.fields = {};
    const rows = (part, list) => list.map(([key, label, unit, kind, tip]) => this.#row(part, key, label, unit, kind, tip));
    const fold = (part, title, ...inside) => {
      const line = el("span", { className: "soft" }), d = el("details", {}, el("summary", {}, el("h4", { textContent: title }), line), ...inside);
      d.addEventListener("toggle", () => { on.open?.(part, d.open); this.#lines(); on.grown?.(); });
      return [d, line];
    };
    this.which = el("div", { className: "which" }, say("For"), this.name = el("button", { className: "name", title: say("Show this node"), onclick: () => on.point(this.name.value) }),
      this.picker = el("select", { "aria-label": say("Sampler"), onchange: () => on.pick(this.picker.value) }), this.show = el("button", { textContent: say("Show"), onclick: () => on.point(this.picker.value) }));
    this.none = el("p", { className: "soft", textContent: say("No MAGI-2 sampler in this workflow. This is the time of the clip below.") });
    this.assumed = el("p", { className: "soft" });
    this.refs = el("p", { className: "why", style: "margin-bottom: 8px" });
    this.note = el("p", { className: "why soft" });
    this.whatif = el("div", { className: "whatif" }, this.iftext = el("p"), this.use = el("button", { textContent: say("Set in the workflow"), onclick: () => on.apply() }), el("button", { textContent: say("Undo"), onclick: () => on.back() }));
    this.time = el("span", { className: "time" }); this.unit = el("span", { className: "unit" });
    this.hint = el("div", { className: "head hint" }, this.hinttext = el("span"), this.first = el("button", { textContent: say("Measure it, 10 s"), title: say("Measures the card and the SSD for a better estimate. About 10 s, longer the first time."), onclick: () => on.measure() }));
    this.range = el("p", { className: "soft" }); this.all = el("p", { className: "why" }); this.bar = el("div", { className: "bar", "aria-hidden": "true" }); this.parts = el("ul", { className: "parts" });
    this.why = el("p", { className: "why" }); this.fit = el("button", { className: "fit" }); this.last = el("p", { className: "why soft" });
    this.sweep = el("section", { className: "sweep" }); this.each = el("section", { className: "each" });
    this.faster = el("section", { className: "faster" });
    [this.clip, this.clipline] = fold("clip", say("Clip"), ...rows("clip", CLIP), this.also = el("p", { className: "soft" }));
    this.better = el("div", { className: "best" }, this.setbest = el("button", { title: say("Memory settings on auto, and more detail where it takes no longer. If the clip does not fit: the largest that does."), onclick: () => on.best() }),
      this.besttext = el("p", { role: "status" }), this.unbest = el("button", { textContent: say("Undo"), onclick: () => on.unbest() }));
    [this.help, this.helpline] = fold("help", say("What would help?"), this.better, this.helpon = el("p", { className: "soft" }), this.helps = el("div"));
    this.sectionHelp = el("section", { className: "faster" }, this.help);
    this.button = el("button", { textContent: say("Measure this PC"), onclick: () => on.measure() });
    this.test = el("button", { onclick: () => on.test() });
    this.cancel = el("button", { textContent: say("Cancel test"), onclick: () => on.cancel() });
    const checks = el("div", { className: "advisor checks" },
      el("div", { className: "head" }, this.button, this.when = el("span", { className: "soft" })),
      el("p", { textContent: say("Measures the card and the SSD for a better estimate. About 10 s, longer the first time.") }),
      el("div", { className: "head" }, this.test, this.cancel),
      this.scope = el("p", { title: say("Computes with made-up numbers and full attention. Your weights, LoRAs, the SSD and decoding are not part of it.") }), this.reason = el("p", { className: "soft" }), this.result = el("p", { role: "status" }));
    [this.pc, this.pcline] = fold("pc", say("This PC"), checks, ...rows("pc", PC));
    [this.files, this.fileline] = fold("files", say("Files"), this.inventory = el("div", { className: "rows" }));
    [this.steps, this.stepline] = fold("steps", say("Step plan"), this.spans = el("div", { className: "rows plan" }));
    [this.more, this.moreline] = fold("more", say("Numbers"), this.memory = el("p"), this.planNote = el("p"), this.reads = el("p"), this.steps, this.provisional = el("p", { className: "soft" }), this.numbers = el("dl"));
    this.more.addEventListener("toggle", () => { if (this.more.open && !this.steps.hidden) this.steps.open = true; });
    this.advisor = el("section", { className: "advisor" }, this.fitline = el("p"), this.warning = el("p"), this.fit, this.files);
    this.root = el("div", { className: "m2e new", "data-wait": say("Estimating the time…") }, el("style", { textContent: STYLE }), this.which, this.none, this.assumed, this.whatif,
      el("div", { className: "top" }, this.time, this.unit), this.range, this.all, this.advisor,
      this.why, this.bar, this.parts, this.refs, this.note, this.last, this.hint,
      this.each, this.sweep, this.faster, this.sectionHelp, this.sectionClip = el("section", {}, this.clip), this.sectionPC = el("section", {}, this.pc),
      this.sectionMore = el("section", { className: "advisor" }, this.more));
    this.which.hidden = this.whatif.hidden = this.hint.hidden = this.fit.hidden = this.faster.hidden = this.last.hidden = this.sweep.hidden = this.each.hidden = true;
  }

  #row(part, key, label, unit, kind, tip) {
    const from = el("span", { className: "soft" });
    const send = (name, e) => { const text = e.value.trim(); this.on.change(part, name, text === "" ? null : name === "bits" || name === "card" || isNaN(text.replace(",", ".")) ? text : Number(text.replace(",", "."))); };
    const field = (name, aria) => {
      const e = Array.isArray(kind) ? el("select", {}, ...kind.map(v => el("option", { value: v, textContent: v }))) : el("input", { type: "text", inputMode: name === "bits" ? "text" : "decimal", autocomplete: "off", spellcheck: false });
      e.setAttribute("aria-label", aria);
      e.title = Array.isArray(kind) ? tip : `${tip} ${say("Leave empty to go back.")}`;
      e.addEventListener("change", () => send(name, e));
      e.addEventListener("keydown", event => { event.stopPropagation(); if (event.key === "Enter") e.blur(); });
      this.fields[name] = { e, from };
      return e;
    };
    const inside = key === "size" ? [field("width", say("Width")), "×", field("height", say("Height")), el("span")] : [field(key, label), el("span", { textContent: unit })];
    const row = el("div", { className: "row" }, el("span", { textContent: label, title: tip }), el("div", { className: "in" }, ...inside), from);
    for (const name of key === "size" ? ["width", "height"] : [key]) this.fields[name].row = row;
    return row;
  }

  #set(name, value, from, typed) {
    const { e, from: note, row } = this.fields[name];
    if (document.activeElement !== e) {
      if (e.tagName === "SELECT" && value != null && ![...e.options].some(o => o.value === String(value))) e.append(el("option", { value, textContent: value }));
      e.value = value ?? "";
    }
    note.textContent = from ?? "";
    row.classList.toggle("typed", !!typed);
  }

  /** The one-line summary of a closed part. */
  #lines() {
    if (!this.a) return;
    const v = k => this.a.clip?.[k]?.value, pc = (this.a.tried ?? this.a.now).pc ?? {}, p = k => pc[k]?.value;
    this.clipline.textContent = this.clip.open ? "" : [`${v("width")} × ${v("height")}`, say`${v("seconds")} s`, say`${v("steps")} steps`, ...(this.a.also ?? []).map(x => x.split(",")[0]),
      this.a.clip?.bits?.fixed ? say`${v("bits")} bits (set by the file)` : say`${v("bits")} bits`, v("clips") > 1 ? say`${v("clips")} clips at once` : say("one clip")].join(", ");
    this.pcline.textContent = this.pc.open ? "" : [this.a.busy === "testing" ? say("Testing…") : this.a.busy === "measuring" ? say("Measuring…") : say("Measure or test"), p("card") ?? say("no RTX card"), p("ram_free_gb") != null && say`${round(p("ram_free_gb"), 0)} GB of RAM free`, p("ssd_gb_s") != null && `SSD ${round(p("ssd_gb_s"))} GB/s`].filter(Boolean).join(", ");
    const r = this.a.tried ?? this.a.now, spans = r.plan?.spans ?? [];
    this.stepline.textContent = this.steps.open || !spans.length ? "" : spans.length === 1 ? stepText(spans[0]) :
      say`${spans.length} ranges · ${[...new Set(spans.map(x => `${x.width}×${x.height}`))].join(" → ")}`;
    this.helpline.textContent = this.help.open ? "" : say("RAM, SSD, card, weights, best values");
    this.moreline.textContent = this.more.open || r.step?.s == null ? "" : say`${round(r.step.s)} s per pass`;
  }

  #advisor(a, r) {
    const files = a.files, items = files?.items ?? [], required = items.filter(x => !x.optional && x.state !== "ready");
    const problems = ["missing", "incomplete", "alternative", "unverified"].map(state => {
      const count = required.filter(x => x.state === state).length;
      return !count ? "" : state === "alternative" ? say`${count} can use installed files` : `${count} ${STATE[state] ?? state}`;
    }).filter(Boolean);
    this.files.hidden = !items.length && !a.sampler;
    this.fileline.classList.toggle("action", files?.ready !== true);
    this.fileline.textContent = (problems.join(", ") || (files?.ready ? say("Required files installed") : say("Could not verify files"))) +
      (files?.max_bits ? ` · ${say`up to ${files.max_bits} bits`}` : "");
    this.inventory.replaceChildren(...items.map(fileRow));

    const p = r.plan ?? {}, s = r.step ?? {}, free = p.usable_gb ?? r.pc?.card_free_gb?.value;
    const line = (e, text) => { e.textContent = text; e.hidden = !text; };
    const budget = p.card_gb == null ? "" : free == null ? `${round(p.card_gb)} GB` : say`${round(p.card_gb)} of ${round(free)} GB (${round(free - p.card_gb)} GB left)`;
    line(this.memory, p.card_gb == null ? "" : say`${r.fits ? say("Should fit") : say("Planned")} · card memory ${budget}. RAM ${round(p.ram_gb)} GB, including ${round(p.kept_in_ram_gb)} GB for experts.`);
    const pass = s.number == null ? say("Typical pass") : say`Step ${s.number}, one pass`;
    line(this.reads, s.read_gb == null ? "" : `${pass} · ${s.expert_gb == null ? "" : `${say`${round(s.expert_gb)} GB of experts.`} `}${say`${round(s.read_gb)} GB read from SSD in about ${round(s.read_s)} s. Reads overlap computation.`}`);
    const left = p.card_gb != null && free != null ? free - p.card_gb : null;
    const fit = left != null && left < 0 ? say("Card memory may be tight.") : say("Should fit.");
    line(this.fitline, r.fits ? fit + (left != null && left >= 0 ? ` ${say`About ${round(left)} GB to spare on the card.`}` : "") : say.heard(r.why));
    // The planner starts with a sentence about tokens. Leave any warnings that follow in view.
    const detail = p.why?.match(/^The (?:whole )?clip is computed [^.]*\btokens\b[^.]*\./)?.[0];
    const more = p.why?.slice(detail?.length ?? 0).trim(), again = r.sentence?.includes("read from the SSD again") && more?.match(/\d+ of \d+ layers are read from the SSD [^.]*\./)?.[0];
    line(this.planNote, [detail, again].filter(Boolean).join(" "));
    line(this.warning, again ? more.replace(again, "").trim() : more);             // the sentence below says it
    const spans = p.spans ?? [];
    this.steps.hidden = !spans.length;
    this.spans.textContent = spans.map(stepText).join("\n");
    line(this.provisional, p.provisional);

    const testing = a.busy === "testing", stopping = a.busy === "cancelling";
    const reason = a.tried ? say("Apply or undo changes to test the workflow on this PC.") : !a.sampler ? say("Connect a sampler to test.") :
      a.test_unavailable || (a.latent ? say("The size of the clip is not known yet.") : a.busy ? say("Wait until ComfyUI is idle.") : "");
    this.test.disabled = !!reason;
    this.test.textContent = stopping ? say("Cancelling…") : testing ? say("Testing…") : say("Test full size");
    this.cancel.hidden = !testing;
    const duration = a.test_seconds ? say`About ${time(a.test_seconds, true)} for one test step.` : say("One test step can take several minutes.");
    this.scope.textContent = [say("Checks if this clip fits on the card."), duration, say("Without the weights and decoding, so the real clip can need more.")].join(" ");
    line(this.reason, testing || stopping ? "" : reason);
    line(this.result, a.testResult);
  }

  /** a: the answer of the server. { samplers, sampler, note, clip: {key: {value, from}}, also, now: estimate, tried: estimate or null, tries: [text], cards, busy } */
  draw(a, state = {}) {
    this.a = a;
    this.root.classList.remove("new");                               // until the first answer, the node says nothing
    const r = a.tried ?? a.now, asked = { clip: state.clip ?? {}, pc: state.pc ?? {} };
    const samplers = a.samplers ?? [], choice = samplers.length > 1;
    this.which.hidden = !samplers.length;
    this.none.hidden = !!samplers.length || !!r.wrong;
    this.assumed.hidden = !a.latent || !samplers.length || !a.clip?.width;
    if (!this.assumed.hidden) {
      const { width, height, seconds } = a.clip;
      this.assumed.textContent = a.latent === "none" ? say`No latent is connected: this is the time for ${round(seconds.value)} s at ${width.value} × ${height.value}.`
        : say`The size of the latent is known only during the run: this is the time for ${round(seconds.value)} s at ${width.value} × ${height.value}.`;
    }
    this.refs.textContent = a.references ?? "";
    this.refs.hidden = !a.references;
    this.name.hidden = choice;
    this.picker.hidden = this.show.hidden = !choice;
    if (choice) { this.picker.replaceChildren(...samplers.map(s => el("option", { value: s.id, textContent: `${s.name} (#${s.id})` }))); this.picker.value = a.sampler; }
    else if (samplers.length) { this.name.value = samplers[0].id; this.name.textContent = samplers[0].name; }
    this.note.textContent = say.heard(a.note ?? "");
    this.note.hidden = !a.note;
    this.whatif.hidden = !a.tries?.length;
    this.iftext.textContent = a.tries?.length ? say`What if: ${a.tries.join(", ")}` : "";
    this.use.hidden = !a.set?.length;
    this.use.disabled = !a.sampler;

    this.#advisor(a, r);
    const fits = r.fits !== false && r.per_clip_s != null, clips = a.clip?.clips?.value ?? 1;
    const several = a.generations ?? [], n = several.length && fits ? r.total_s / r.per_clip_s : 1;       // low_s and high_s are per clip
    const rough = r.exact === false, about = s => rough ? coarse(s) : time(s, true);
    this.time.textContent = fits ? rough ? between(r.low_s * n, r.high_s * n) : time(several.length ? r.total_s : r.per_clip_s, true) : r.wrong || r.fits ? say("No time estimate") : r.try ? say("May not fit") : say("Not on this PC");
    this.unit.textContent = !fits ? "" : several.length ? say`for all ${several.length} generations` : !rough && a.tried && a.now?.per_clip_s != null ? say`per clip, instead of ${time(a.now.per_clip_s, true)}` : say("per clip");
    if (fits && !a.files?.ready) this.unit.textContent = say`${this.unit.textContent} if files are ready`;
    this.range.textContent = fits && !rough && r.low_s != null ? say`Between ${time(r.low_s, true)} and ${time(r.high_s, true)}.` : "";
    this.all.textContent = say`All ${clips} clips: ${about(r.total_s)}`;
    this.all.hidden = !fits || clips < 2 || several.length > 0;
    this.range.hidden = !this.range.textContent;
    this.bar.hidden = this.parts.hidden = !fits;
    const after = fits ? r.parts.reduce((s, p) => s + (p.key === "decode" || p.key === "save" ? p.s : 0), 0) : 0;
    const parts = fits ? [...r.parts.filter(p => p.key !== "decode" && p.key !== "save"), { key: "decode", s: after }].filter(p => p.s >= .5) : [];
    this.bar.replaceChildren(...parts.map(p => { const i = el("i", { className: p.key, title: `${partName(p)}: ${time(p.s)}` }); i.style.flex = `${p.s} 1 0`; return i; }));
    this.parts.replaceChildren(...parts.map(p => el("li", {}, el("i", { className: p.key }), `${partName(p)} `, el("span", { className: "soft", textContent: rough ? coarse(p.s) : time(p.s) }))));
    this.why.textContent = fits ? say.heard(r.sentence ?? "") : "";
    this.why.hidden = !this.why.textContent;
    this.fit.hidden = fits || !r.largest;
    if (!this.fit.hidden) { this.fit.textContent = say`Try ${said(r.largest.clip)}`; this.fit.onclick = () => this.on.change("clip", null, r.largest.clip); }
    const l = a.now?.learned;
    this.last.hidden = !l?.last_measured_s;
    this.last.textContent = this.last.hidden ? "" : say`The steps of your last clip: estimated ${time(l.last_estimated_s, true)}, took ${time(l.last_measured_s)}.`;

    this.each.hidden = !several.length;
    this.each.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: say("Generations") }), el("span", { className: "soft right", style: "padding: 0", textContent: say("steps done after") })), el("table", {}, ...several.map((g, i) => {
      const at = r.generations?.[i];
      return el("tr", {}, el("td", {}, el("button", { className: "name", title: say("Show this node"), textContent: `${i + 1}. ${g.name}`, onclick: () => this.on.point(g.id) }), el("div", { className: "soft", textContent: [`${g.width} × ${g.height}`, say`${round(g.seconds)} s`, say`${g.steps} steps`, say`${g.bits} bits`].join(", ") })),
        el("td", { textContent: !at ? "" : at.fits === false ? say("may be too large") : at.done_s == null ? "" : about(at.done_s) }));
    })));

    const sweep = several.length ? [] : r.sweep ?? [];
    this.sweep.hidden = !sweep.length;
    this.sweep.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: say("Clips at once") }), el("span", { className: "soft right", style: "padding: 0", textContent: say("time per clip") })), el("div", { className: "all" }, ...sweep.map(x => {
      const on = x.clips === clips, tried = on && "clips" in asked.clip;
      const all = x.clips === 1 ? say`One clip: ${about(x.total_s)}` : say`All ${x.clips} clips: ${about(x.total_s)}`;
      return el("button", { "aria-pressed": on, disabled: !x.fits, title: !x.fits ? say("Too much for the memory of this card.") : on ? all : say`${all}. Try it here, the workflow stays as it is.`,
        onclick: () => tried ? this.on.change("clip", "clips", null) : on || this.on.change("clip", "clips", x.clips) },
        `${x.clips}`, el("b", { textContent: x.fits ? about(x.per_clip_s) : "–" }), el("small", { textContent: !x.fits ? say("does not fit") : x.clips === r.best_clips ? say("best") : "" }));
    })), ...(r.best_clips === 1 ? [el("p", { className: "soft", style: "margin-top: 4px", textContent: say("On this PC, several at once save little.") })] : []));

    const faster = a.now?.fits !== false ? a.now?.faster ?? [] : [];
    this.faster.hidden = !faster.length || this.help.open;             // the longer list has them too
    this.faster.replaceChildren(el("div", { className: "head" }, el("h4", { textContent: say("Faster with") }), el("span", { className: "soft right", textContent: say("per clip") })), ...faster.map(f => {
      const [part, change] = Object.entries(f.change)[0], on = Object.entries(change).every(([k, v]) => asked[part][k] === v);
      return el("button", { "aria-pressed": on, title: on ? say("Undo") : say("Try it here. The workflow stays as it is."), onclick: () => on ? this.on.back() : this.on.change(part, null, change) }, el("span", { textContent: f.text }), el("b", { textContent: about(f.per_clip_s) }));
    }));

    this.#help(a, r, asked, about);

    const size = "width" in asked.clip || "height" in asked.clip;
    for (const [name, c] of Object.entries(a.clip ?? {})) if (this.fields[name]) {
      const typed = !c.fixed && (name === "width" || name === "height" ? size : name in asked.clip);
      this.fields[name].e.disabled = !!c.fixed;
      this.#set(name, c.value, typed ? say("typed") : c.from, typed);
    }
    this.also.textContent = a.also?.length ? say`Also counted: ${a.also.join(", ")}.` : "";
    this.also.hidden = !a.also?.length;

    const pc = r.pc ?? {}, cards = this.fields.card.e;
    if (a.cards && cards.options.length < a.cards.length) cards.replaceChildren(...a.cards.map(c => el("option", { value: c, textContent: c })));
    for (const [name] of PC) {
      const x = pc[name]?.value, typed = name in asked.pc;
      this.#set(name, x == null ? "" : name === "card" ? x : round(x), typed ? (name !== "card" ? say("typed") : pc[name]?.calculated ? say("calculated") : say("chosen")) : x == null ? name === "card" ? say("none found") : "" : FROM[pc[name]?.from] ?? pc[name]?.from, typed);
    }
    if (r.pc && pc.card?.value == null && !r.wrong && !this.opened) this.opened = this.pc.open = true;      // the sentence asks to choose a card
    this.when.textContent = pc.measured_at ? say`Measured on ${pc.measured_at}` : say("Not measured yet");
    const newCard = pc.card?.calculated && !["measured", "learned"].includes(pc.card_speed?.from) && !("card" in asked.pc), newDisk = pc.ssd_gb_s?.from === "guessed";
    const wide = fits && rough && r.high_s > 2 * r.low_s;             // more than two to one: say why
    const because = pc.card?.calculated && !["measured", "learned"].includes(pc.card_speed?.from) ? say("The range is wide because this card has not been measured yet.") : several.length ? say("The range is wide because different generations in one run have not been measured yet.")
        : newDisk ? say("The range is wide because the speed of your SSD is not known yet.") : pc.card_speed?.from === "measured" ? say("The range is wide because this PC has not made a clip yet.") : "";
    this.hinttext.textContent = wide && because ? because : newCard ? say("This card has not been measured yet, so this is a rough guess.") : newDisk ? say("How fast your SSD reads is not known yet.") : say.heard((r.note ?? "").replace(/ Measure this PC.*$/, ""));
    this.hint.hidden = !fits || !this.hinttext.textContent;
    this.sectionPC.hidden = !a.cards && !a.sampler;
    this.first.hidden = this.sectionPC.hidden || (!newCard && !newDisk);
    this.button.disabled = this.first.disabled = !!a.busy;
    this.first.textContent = a.busy === "measuring" ? say("Measuring…") : say("Measure it, 10 s");
    this.button.textContent = a.busy === "measuring" ? say("Measuring…") : say("Measure this PC");

    this.sectionClip.hidden = several.length > 0 || !a.clip?.width;
    const numbers = this.#numbers(r);
    this.sectionMore.hidden = !numbers.length && this.steps.hidden && this.reads.hidden && this.planNote.hidden && this.provisional.hidden;
    this.numbers.replaceChildren(...numbers.flatMap(([k, x]) => [el("dt", { textContent: k }), el("dd", { textContent: x })]));
    this.#lines();
    this.on.grown?.();
  }

  /** What would help: each with the time of this clip, and the button for the best values. a.did: what the button changed, until Undo. */
  #help(a, r, asked, about) {
    this.sectionHelp.hidden = !!r.wrong && !a.help;
    const rows = a.help, best = a.best, change = best?.set ?? [];
    this.better.hidden = !a.did && !best;
    this.setbest.hidden = !change.length;
    const pc = Object.keys(asked.pc).length > 0;
    this.setbest.textContent = pc ? say("Set the best values for that PC") : say("Set the best values for this PC");
    this.unbest.hidden = !a.did;
    const from = best?.was_s, to = best?.per_clip_s;
    this.besttext.textContent = a.did ? say`Changed: ${a.did}` : !change.length ? r.fits === false ? say("No value in the workflow makes it fit.") : pc ? say("The workflow already has the best values for that PC.") : say("The workflow already has the best values for this PC.")
      : [change.map(c => c.text).join(", "), to == null ? "" : from == null ? say`then it fits: ${about(to)}` : from - to >= 1 ? say`${about(to)} instead of ${about(from)}` : ""].filter(Boolean).join(" · ");
    this.helpon.textContent = !rows ? say("Calculating…") : pc ? say("On top of what you typed. Time per clip:") : say("Time per clip. Click a line to try it, the workflow stays as it is.");
    this.helps.replaceChildren(...(rows ?? []).map(f => {
      if (f.nothing) return el("div", { className: "nothing soft" }, el("span", { textContent: say.heard(f.text) }), el("span", { textContent: f.fits === false ? say("not enough to make it fit") : say("nothing to gain here") }));
      const [part, values] = Object.entries(f.change)[0], time = f.exact === false ? coarse(f.per_clip_s) : about(f.per_clip_s);
      const tip = [f.installed === false ? say("Not installed.") : "", part === "clip" ? say("Other precision, so the clip looks a little different.") : "", say("Try it here. The workflow stays as it is.")].filter(Boolean).join(" ");
      return el("button", { title: tip, onclick: () => this.on.change(part, null, values) }, el("span", { textContent: say.heard(f.text) }),
        el("span", {}, el("b", { textContent: time }), el("span", { className: "soft", textContent: ` · ${f.gain_s == null ? say("fits") : say`saves ${coarse(f.gain_s)}`}` })));
    }));
  }

  #numbers(r) {
    const s = r.step ?? {}, p = r.plan ?? {}, have = (x, f) => x == null ? null : f(x);
    return [[say("Per pass"), have(s.s, x => say`${round(x)} s`)],
      [say("Reading from the SSD, per pass"), have(s.read_s, x => say`${round(x)} s` + (s.read_gb != null ? `, ${round(s.read_gb)} GB` : ""))],
      [say("Computing on the card, per pass"), have(s.card_s, x => say`${round(x)} s`)],
      [say("RAM to card, per pass"), have(s.link_s, x => say`${round(x)} s`)],
      [say("Tokens"), have(p.tokens, x => x.toLocaleString("en"))],
      [say("Bits per weight, by pass"), have(p.bits, b => b.length > 2 && b.slice(1).every(x => x === b[1]) ? say`${round(b[0], 2)}, then ${round(b[1], 2)}` : b.map(x => round(x, 2)).join(" "))],
      [say("Experts kept on the card"), have(p.kept_on_card_gb, x => `${round(x)} GB`)],
      [say("Experts kept in RAM"), have(p.kept_in_ram_gb, x => `${round(x)} GB`)],
      [say("Layers that wait in RAM"), have(p.layers_in_ram, x => say`${x} of ${40}`)],
      [say("Layers read from the SSD, per step"), have(p.layers_from_ssd || null, x => say`${x} of ${40}`)],
      [say("Computed in pieces of"), have(p.piece || null, x => say`${x.toLocaleString("en")} tokens`)],
      [say("Tokens that wait in RAM"), have(p.waiting || null, x => x.toLocaleString("en"))],
      [say("Card memory used"), have(p.card_gb, x => `${round(x)} GB`)],
      [say("RAM used"), have(p.ram_gb, x => `${round(x)} GB`)],
      ["PCIe", have(r.pc?.pcie_gb_s?.value, x => `${round(x)} GB/s, ${FROM[r.pc.pcie_gb_s.from] ?? r.pc.pcie_gb_s.from}`)]].filter(([, x]) => x != null);
  }
}
