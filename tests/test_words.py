"""The translations of what the page shows: each keeps its values and the nodes' names, and the names of the example workflows can be names of files."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "locales"))
import words  # noqa: E402

code = r'''say("A \"b\"") + this.say("no") + say`${say`${n} files`} in ${f({ a: `}` })}` + say('It\'s') + say(name)'''
assert words.said(code) == ['A "b"', "{0} in {1}", "{0} files", "It's"], words.said(code)
assert words.wrong("{0} of {1}", "{1} / {0}") is None and words.wrong("{0} of {1}", "{0}") and words.wrong("Press 'Load Model'", "Drück")

templates = (ROOT / "web" / "templates.js").read_text(encoding="utf-8")
names = re.findall(r'^  "?\w+"?: (?:say\()?"([^"]+)"', templates[templates.index("const NAMES"):templates.index("\n};")], re.M)
assert len(names) > 30
now = words.texts()
for language in words.LANGUAGES:
    known = words.read(language)
    for text, translation in known.items():
        assert not (why := words.wrong(text, translation)), (language, why, text, translation)
    shown = [known.get(n, n) for n in names]
    assert len(set(shown)) == len(shown), language
    assert not [s for s in shown if re.search(r'[\\/:*?"<>|]', s)], (language, shown)
    print(f"{language}: {sum(t in known for t in now)} of {len(now)} texts")
python = "".join(f.read_text(encoding="utf-8") for f in (*ROOT.glob("*.py"), *(ROOT / "engine").glob("*.py")) if f.name != "experts.py").replace("\\n", "\n")
gone = [text for text in words.HEARD if (part := max(re.split(r"\{\d+\}|, (?=\{\d)", text), key=len).strip(" .,")) not in python and not re.search("layers do not fit in RAM|part of its data waits", part)]   # put together from pieces
sys.path.insert(0, str(ROOT))
from engine import download
numbers = lambda s: (lambda seen: re.sub(r"\d+(?:\.\d+)*", lambda m: f"{{{next(seen)}}}", s))(iter(range(9)))
lost = [s for _, says, _, why in download.WEIGHTS.values() for s in (says, *re.split(r"(?<=\.) (?=[A-Z]|\d+%)", why)) if s and not {s, numbers(s)} & set(words.HEARD)]
assert not lost, ("'Download' says these only in English, see HEARD in locales/words.py", lost)
assert not gone, ("Python no longer writes these texts, see HEARD in locales/words.py", gone)
notes, titles = words.ours()
for language in words.LANGUAGES:
    have = words.read_notes(language)
    for part in have.values():
        for text, translation in part.items():
            assert not (why := words.wrong_note(text, translation)), (language, why, text, translation)
    assert set(titles) <= set(have["titles"]), (language, "group titles without translation: python3 locales/words.py --missing-notes")
missing = [note[:60] for note in notes if words.fingerprint(note) not in words.known()]
assert not missing, ("the page doesn't know these notes as ours yet: python3 locales/words.py --known", missing)
print("ok")
