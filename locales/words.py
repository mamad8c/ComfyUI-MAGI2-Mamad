"""The texts that the page itself shows, in ten languages: web/words/LANGUAGE.json, {English text: translation}. web/words.js reads them.

python3 locales/words.py                    counts what each language has, and lists the texts that no say() looks up
python3 locales/words.py --missing fr       prints the texts without a French translation, as JSON to fill in
python3 locales/words.py --add fr FILE      takes that JSON, and drops what the page no longer says

The notes and group titles of the example workflows, web/words/notes/LANGUAGE.json, for web/notes.js:
python3 locales/words.py --known            after a note was changed or added: the page then knows it as ours. Without it the note stays English
python3 locales/words.py --missing-notes fr, --add-notes fr FILE
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB, WORDS = ROOT / "web", ROOT / "web" / "words"
LANGUAGES = ("zh", "zh-TW", "ja", "ko", "fr", "es", "pt-BR", "ru", "it", "tr")
ESCAPES = {"n": "\n", "t": "\t"}


# What Python writes and the page translates with say.heard(), sentence by sentence, {0}, {1} for the numbers: the time of a clip, and the grey hints in the text boxes.
# Reports and errors aren't among them: people search for the English text.
HEARD = [
    "{0} steps", "{0} step", "Changing the size", "Checking the card, only the first time", "Prompt and references",
    "ComfyUI finds no NVIDIA card in this PC.", "Choose a card to see how long it would take.",
    "The SSD sets the pace: reading takes {0} seconds per step, the card needs only {1}.",
    "The card sets the pace: it computes {0} seconds per step, reading takes only {1}.",
    "SSD and card are well matched: both need about {0} seconds per step.",
    "The link between RAM and card sets the pace: {0} seconds per step.",
    "Seconds per step: {0} at {1} × {2}, {3} at {4} × {5}.",
    "Seconds per step: {0} at {1} × {2}, {3} at {4} × {5}, {6} at {7} × {8}.",
    "To save memory, the clip is computed in pieces.", "To save memory, the clip is computed in pieces, and part of its data waits in RAM.",
    "{0} of the {1} layers do not fit in RAM and are read from the SSD again in every step.",
    "This PC is measured, but it has not made a clip yet.", "Its first clips can make this time more precise.",
    "The speed of this card is only calculated, not measured, so this is a rough guess.", "Measure this PC for a better one.",
    "This clip needs a way of computing that saves memory.", "Its time is only calculated, not measured.",
    "The time of Mamad-Attn is only calculated here, not measured.", "The time with small steps is only calculated, not measured.",
    "Close other programs first, then it should run, in about {0} min per clip.", "Probably does not fit.", "You can still try.", "Missing: {0} GB of card memory.", "Missing: {0} GB of RAM.", "Missing: {0} GB of card memory and {1} GB of RAM.",
    "Choose a shorter clip.", "Choose a smaller picture.", "Choose a smaller or shorter clip.", "Make fewer clips at once.", "Lower ram_gb in 'Load Model', or set it to 0.", "Close other programs, or use a PC with more memory.",
    "Generation {0} probably does not fit on this PC, not even alone.",
    "{0} GB of RAM", "An SSD that reads {0} GB/s", "A second SSD as fast as yours, with a copy of the weights", "Weights: 1, 2 and 4 bits", "Weights: QTIP Mix, 1.58 bits", "Weights: QTIP, 2 bits", "Weights: 4 bits",
    "Close other programs that use the card", "More RAM", "More RAM, as long as ram_gb sets a limit", "A faster or second SSD", "Another card", "Other weights",
    "{0} bits, best picture, for a fast SSD ({1} GB/s)", "{0} bits, for a slower SSD or a small disk", "QTIP Mix with {0}% of the experts", "the other experts of QTIP Mix", "the other experts for your earlier download", "ours, {0} to {1} bits", "Alissonerdx, {0} bits", "ours, {0} and {1} bits",
    "By Alissonerdx.", "On a slower SSD, a clip can take three times as long.", "Some fine detail is lost.", "Experimental.", "The clip comes out differently than with all.", "Skin gets smoother, and eyes and hair lose detail.", "You can add the other experts later.", "75% is the smallest size that we recommend.",
    "The choice of experts for 75% and 50% is new.", "With the others, your files can use it too.",
    "{0} to {1} bits: quality in the sampler sets how many.", "More: cleaner details, slower.",
    "{0} steps instead of {1}", "a sharper preview", "reads the prompt", "makes the pictures", "makes the sound", "writes the prompts", "enlarges the clip after the small steps", "cleaner noises, the same picture", "the refiner", "the refiner, unpacked", "the refiner in one step",
    "MAGI-{0}, {1} bit", "MAGI-{0}, {1} bits", "MAGI-{0}, from {1} to {2} bits", "MAGI-{0}, the rest", "MAGI-{0} with half of its experts", "a quarter more of the experts", "the other experts",
    "What is the same in every scene: the place, the light, the style",
    "People and things that come back, one line each:\nwoman: about sixty, short grey hair, yellow raincoat\ndog: small and brown, red collar",
    "Your idea in one sentence, in any language", "The written prompt appears here.", "You can change it.",
    "One name per line", "A folder of clips", "Prompt {0}: what happens in clip {1}\nOr paste a whole list of prompts here.", "Prompt {0}: what happens in clip {1}",
]


def string(code, at):
    """The quoted text that begins at `at` -> (text, where it ends)."""
    quote, text, at = code[at], "", at + 1
    while code[at] != quote:
        if code[at] == "\\":
            at += 1
            text += ESCAPES.get(code[at], code[at])
        else:
            text += code[at]
        at += 1
    return text, at + 1


def template(code, at):
    """The `text` that begins at `at` -> (text with {0}, {1}, the code of its values, where it ends)."""
    text, values, at = "", [], at + 1
    while code[at] != "`":
        if code.startswith("${", at):
            start = at = at + 2
            depth = 1
            while depth:
                if code[at] in "\"'":
                    at = string(code, at)[1]
                elif code[at] == "`":
                    at = template(code, at)[2]
                else:
                    depth += {"{": 1, "}": -1}.get(code[at], 0)
                    at += 1
            text += "{%d}" % len(values)
            values.append(code[start:at - 1])
        elif code[at] == "\\":
            text += ESCAPES.get(code[at + 1], code[at + 1])
            at += 2
        else:
            text += code[at]
            at += 1
    return text, values, at + 1


def said(code):
    """Every text that say() looks up, in the order of the code."""
    found = []
    for m in re.finditer(r"(?<![\w.$])say(?=`|\([\"'])", code):
        text = template(code, m.end())[0] if code[m.end()] == "`" else string(code, m.end() + 1)[0]
        found.append(text)
    return found


def texts(web=WEB):
    return list(dict.fromkeys(t for file in sorted(web.glob("*.js")) if file.name != "words.js" for t in said(file.read_text(encoding="utf-8"))) | dict.fromkeys(HEARD) | dict.fromkeys(converted(web)))


def converted(web=WEB):
    """What web/convert_core.js and the tables of other packs' nodes say in the note of a changed workflow."""
    code = (web / "convert_core.js").read_text(encoding="utf-8")
    nodes = [n for file in sorted(web.glob("convert_*.json")) for n in json.loads(file.read_text(encoding="utf-8"))["nodes"].values()]
    return [json.loads(t) for t in re.findall(r'"(?:[^"\\]|\\.)*"', "".join(re.findall(r"this\.say\(node, ([^;]*)\);", code))) if " " in t] + [t for n in nodes for t in (*n.get("say", ()), *(x["say"] for x in n.get("lost", ())))]


def unsaid(web=WEB):
    """Texts that look as if the page showed them, without say()."""
    show = re.compile(r"(?:textContent|title|label|tooltip|content|name|detail|text)\s*[:=]\s*(\"[A-Z][^\"\\]* [^\"]*\"|`[A-Z][^`]*`)")
    return [(file.name, m[1]) for file in sorted(web.glob("*.js")) for m in show.finditer(file.read_text(encoding="utf-8"))]


def read(language):
    file = WORDS / f"{language}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


# ---- the notes and group titles of the example workflows

VALUES = re.compile(r"https?://[^\s)]+|\b\d+\.\d+\.\d+\b")            # links and versions, as in web/notes.js
NOTES = WORDS / "notes"


def ours(folder=ROOT / "workflows"):
    """All notes and all group titles, the main workflow's first."""
    notes, titles = [], []
    for file in sorted(folder.glob("*.json"), key=lambda f: ("home_main" not in f.name, f.name)):
        workflow = json.loads(file.read_text(encoding="utf-8"))
        for graph in (workflow, *workflow.get("definitions", {}).get("subgraphs", [])):
            notes += [n["widgets_values"][0] for n in graph["nodes"] if n["type"] == "MarkdownNote"]
            titles += [g["title"] for g in graph.get("groups", [])]
    return list(dict.fromkeys(notes)), list(dict.fromkeys(titles))


def lines(note):
    """The lines of a note, with {0}, {1} for links and versions."""
    found = []
    for line in note.split("\n"):
        count = iter(range(99))
        if line.strip():
            found.append(VALUES.sub(lambda _: "{%d}" % next(count), line))
    return found


def fingerprint(text):
    h = 2166136261
    for c in text:
        h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
    return f"{h:x}"


def known():
    file = NOTES / "known.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []


def read_notes(language):
    file = NOTES / f"{language}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {"titles": {}, "lines": {}}


def wrong_note(text, translation):
    """What is wrong with a translated line or title, or None."""
    if why := wrong(text, translation):
        return why
    if (number := re.match(r"\d+\. |- ", text)) and not translation.startswith(number[0]):
        return f"begins without {number[0]!r}"
    if sorted(re.findall(r"`[^`]+`", text)) != sorted(re.findall(r"`[^`]+`", translation)):
        return "other `values`"
    if text.count("*") != translation.count("*"):
        return "other *marks*"
    return None


def add_notes(language, new):
    old, (notes, titles) = read_notes(language), ours()
    now = {"titles": titles, "lines": list(dict.fromkeys(line for note in notes for line in lines(note)))}
    out = {part: {t: v for t in now[part] if (v := new.get(t) or old[part].get(t))} for part in now}
    for part in out.values():
        for text, translation in part.items():
            if why := wrong_note(text, translation):
                sys.exit(f"{language}: {why}: {text!r} -> {translation!r}")
    NOTES.mkdir(parents=True, exist_ok=True)
    (NOTES / f"{language}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


def wrong(text, translation):
    """What is wrong with a translation, or None. The page puts its values in place of {0}, {1}."""
    if not isinstance(translation, str) or not translation.strip():
        return "empty"
    if sorted(re.findall(r"\{\d+\}", text)) != sorted(re.findall(r"\{\d+\}", translation)):
        return "other values"
    for name in re.findall(r"'([A-Z][^']*)'(?!\w)", text):               # nodes keep their names. Entries of ComfyUI's menus are in its own language
        if f"'{name}'" not in translation and not name.startswith("Open "):
            return f"without '{name}'"
    return None


def add(language, new):
    known, now = {**read(language), **new}, texts()
    for text in now:
        if text in known and (why := wrong(text, known[text])):
            sys.exit(f"{language}: {why}: {text!r} -> {known[text]!r}")
    WORDS.mkdir(exist_ok=True)
    (WORDS / f"{language}.json").write_text(json.dumps({t: known[t] for t in now if t in known}, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    given = sys.argv[1:]
    if given[:1] == ["--missing"]:
        have = read(given[1])
        print(json.dumps({t: "" for t in texts() if t not in have}, ensure_ascii=False, indent=1))
    elif given[:1] == ["--add"]:
        add(given[1], {k: v for k, v in json.loads(Path(given[2]).read_text(encoding="utf-8")).items() if v})
    elif given == ["--known"]:
        NOTES.mkdir(parents=True, exist_ok=True)
        (NOTES / "known.json").write_text(json.dumps(sorted({*known(), *map(fingerprint, ours()[0])})) + "\n", encoding="utf-8")
    elif given[:1] == ["--missing-notes"]:
        have, (notes, titles) = read_notes(given[1]), ours()
        print(json.dumps({t: "" for t in (*titles, *(line for note in notes for line in lines(note))) if t not in have["titles"] and t not in have["lines"]}, ensure_ascii=False, indent=1))
    elif given[:1] == ["--add-notes"]:
        add_notes(given[1], {k: v for k, v in json.loads(Path(given[2]).read_text(encoding="utf-8")).items() if v})
    else:
        now = texts()
        for language in LANGUAGES:
            have, notes, (all_notes, titles) = read(language), read_notes(language), ours()
            whole = sum(all(line in notes["lines"] for line in lines(note)) for note in all_notes)
            print(f"{language:6} {sum(t in have for t in now)} of {len(now)}" + (f", {left} no longer said" if (left := sum(t not in now for t in have)) else "")
                  + f". Examples: {sum(t in notes['titles'] for t in titles)} of {len(titles)} group titles, {whole} of {len(all_notes)} notes")
        for file, text in unsaid():
            print(f"without say(): {file}: {text}")
