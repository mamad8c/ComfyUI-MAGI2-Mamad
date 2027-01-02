// The page's texts in other languages: web/words.js. Without a page (as here) and without a language file, everything stays English.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { LANGUAGES, nearest, say, use } from "../web/words.js";

const n = 3;
assert.equal(say("Close"), "Close");
assert.equal(say`Step ${n} of ${8}`, "Step 3 of 8");
use({ "Close": "关闭", "Step {0} of {1}": "共 {1} 步，第 {0} 步", "Stop": "", "Undo": 5 });
assert.equal(say("Close"), "关闭");
assert.equal(say`Step ${n} of ${8}`, "共 8 步，第 3 步");
assert.equal(say`Step ${"{1}"} of ${8}`, "共 8 步，第 {1} 步");            // a value is never read as a place
assert.equal(say("Stop"), "Stop");                                    // empty or broken: English
assert.equal(say("Undo"), "Undo");
assert.equal(say("constructor"), "constructor");
const heard = { "75% is enough.": "75 % suffisent.", "{0} bits, for a fast SSD ({1} GB/s)": "{0} bits, SSD rapide ({1} GB/s)", "Skin gets smoother.": "La peau devient plus lisse." };
use(heard);
assert.equal(say.heard("Skin gets smoother. 75% is enough."), "La peau devient plus lisse. 75 % suffisent.");             // found with its numbers, or with any
assert.equal(say.heard("4 bits, for a fast SSD (7 GB/s)"), "4 bits, SSD rapide (7 GB/s)");
assert.equal(say.heard("Skin gets smoother. Nobody translated this."), "Skin gets smoother. Nobody translated this.");
for (const broken of [null, undefined, "<html>", 404]) { use(broken); assert.equal(say("Close"), "Close"); }

for (const [asked, found] of [["zh", "zh"], ["zh-CN", "zh"], ["zh-TW", "zh-TW"], ["zh-HK", "zh-TW"], ["pt", "pt-BR"], ["pt-BR", "pt-BR"], ["fr-CA", "fr"], ["JA", "ja"], ["en", undefined], ["de", undefined], ["", undefined], [null, undefined]])
  assert.equal(nearest(asked), found, asked);
for (const l of LANGUAGES) assert.ok(Object.keys(JSON.parse(readFileSync(new URL(`../web/words/${l}.json`, import.meta.url), "utf8"))).length > 300, l);

// On a page: the setting comes first, then the page, then the browser. A file that can't be read leaves everything English.
const url = new URL("../web/words.js", import.meta.url).href, warn = console.warn;
console.warn = () => {};
let asked = [], reply = () => ({ ok: true, json: async () => ({ Close: "Fermer" }) });
globalThis.fetch = async address => { asked.push(String(address).split("/").at(-1)); return reply(); };
const page = async (setting, lang, i) => {
  globalThis.document = { documentElement: { lang } };
  globalThis.app = setting && { extensionManager: { setting: { get: () => setting } } };
  return (await import(`${url}?${i}`)).say("Close");
};
assert.equal(await page("fr", "en", 1), "Fermer");
assert.equal(await page(null, "fr-FR", 2), "Fermer");
assert.equal(await page("de", "fr", 3), "Close");                    // German isn't there: English, not the page's other language
assert.equal(await page("en", "fr", 4), "Close");
assert.deepEqual(asked, ["fr.json", "fr.json"]);                       // English asks for nothing
reply = () => ({ ok: false });
assert.equal(await page("fr", "", 5), "Close");
reply = () => { throw new Error("no connection"); };
assert.equal(await page("fr", "", 6), "Close");
reply = () => ({ ok: true, json: async () => JSON.parse("<html>") });
assert.equal(await page("fr", "", 7), "Close");
console.warn = warn;
console.log("words: ok");
