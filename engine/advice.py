"""What would help? Every purchase and every free change, each with the time of this clip, and the values that are best for this PC. Counts nothing itself: ask() is the
same question that a typed value asks, so a row shows what the panel says after a click on it. For nodes_estimate.py; no card needed."""
import math

GAIN = .05                                                                    # less than this is no gain: the estimate isn't more exact
RAM = {32: 26, 64: 58, 96: 90, 128: 122, 192: 186, 256: 250}                 # GB in the PC: what is usually free of it
SSD = 7, 12
CARDS = "RTX 5070 Ti", "RTX 3090", "RTX 5080", "RTX 4090", "RTX 5090", "RTX PRO 6000"
WEIGHTS = {"ours": ("ours", "Weights: 1, 2 and 4 bits"), "qtip15": ("mix", "Weights: QTIP Mix, 1.58 bits"), "qtip": ("qtip", "Weights: QTIP, 2 bits"), "w4a8": ("w4a8", "Weights: 4 bits")}       # as in estimate.ONE: (as in download.FILES, its words)
NOTHING = dict(ram="More RAM", ssd="A faster or second SSD", card="Another card", weights="Other weights")
LOADER = dict(ram_gb=0, trunk_layers=-1, card_gb=-1, piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto", read_ahead="auto")      # 'Load Model' plans these itself


def said():
    """The changes whose words are not those of nodes_estimate.WORDS, as 'Faster with' has them."""
    return [*({"text": f"{gib} GB of RAM", "change": {"pc": {"ram_free_gb": free}}} for gib, free in RAM.items()),
            *({"text": text, "change": {"clip": {"weights": key}}} for key, (_, text) in WEIGHTS.items())]


def rows(pc, weights, known):
    """[(group, text, change)] for a PC: {"card", "ram_free_gb", "ssd_gb_s"}. weights: what is loaded, a key of WEIGHTS, or None: leave them out. known: a card's name -> its entry."""
    out, ram, ssd = [], pc.get("ram_free_gb"), pc.get("ssd_gb_s")
    if ram is not None:
        out += [("ram", f"{gib} GB of RAM", {"pc": {"ram_free_gb": free}}) for gib, free in RAM.items() if free > ram + 8][:3]
    if ssd:
        out += [("ssd", f"An SSD that reads {speed} GB/s", {"pc": {"ssd_gb_s": speed}}) for speed in SSD if speed > 1.2 * ssd]
        out.append(("ssd", "A second SSD as fast as yours, with a copy of the weights", {"pc": {"ssd_gb_s": round(2 * ssd, 1)}}))
    out += [("card", name, {"pc": {"card": name, "card_free_gb": None}}) for name in CARDS if name != known(pc.get("card") or "")]
    out += [("weights", text, {"clip": {"weights": key}}) for key, (_, text) in WEIGHTS.items() if weights and key != weights]
    return out


def helps(ask, base, tries, free=()):
    """The rows for the page, most seconds saved first, then what brings nothing, one line per kind.
    ask({"clip", "pc"}) -> an estimate; base: that of the PC as it is; tries: rows(); free: the entries of 'Faster with' that cost nothing."""
    now = base.get("per_clip_s") if base.get("fits") else None
    out, seen = [], []
    for f in free:
        out.append({"group": "free", "text": f["text"], "change": f["change"], "per_clip_s": f["per_clip_s"], "exact": True})
    for group, text, change in tries:
        r = ask({"clip": {}, "pc": {}, **change})
        if r.get("wrong"):                                                    # this clip has no estimate with it
            continue
        seen.append(group)
        if r.get("fits") and (now is None or r["per_clip_s"] < (1 - GAIN) * now):
            out.append({"group": group, "text": text, "change": change, **{k: r[k] for k in ("per_clip_s", "low_s", "high_s", "exact")}})
    for one in out:
        one["gain_s"] = None if now is None else round(now - one["per_clip_s"], 1)      # None: only with it, the clip fits
    out.sort(key=lambda one: round(math.log(one["per_clip_s"]) / .02))           # 2% apart is the same: the smaller purchase stays in front
    return out + [{"group": g, "text": NOTHING[g], "nothing": True, "fits": now is not None} for g in dict.fromkeys(seen) if not any(one["group"] == g for one in out)]


def best(graph, samplers, answer, value, above, clip=None):
    """The values for this PC that cost no quality: {"set": [{node, input, value, old, text}], "per_clip_s", "was_s"}.
    graph: as the page sent it. samplers: the ids that count. answer(graph) -> the estimate. value(graph, id, input) -> (value, id, input) where it is written, above(graph, id) -> all nodes before it.
    clip(graph, estimate) -> (the same list for the largest clip that fits, its estimate), if nothing else helps."""
    was = answer(graph)
    now, out = was, []
    near = set().union(*(above(graph, at) for at in samplers)) if samplers else set()
    kind = lambda name: [at for at in graph if at in near and graph[at]["class_type"] == name]

    def attempt(changes, better):
        """changes: [(node, input, value)]. Kept if better(the new time, the time now) or if only with them the clip fits."""
        nonlocal graph, now
        found = []
        for at, name, new in changes:
            old, node, slot = value(graph, at, name)
            if node is not None and old is not None and old != new and not any(f["node"] == node and f["input"] == slot for f in found):
                found.append({"node": node, "input": slot, "value": new, "old": old, "text": f"{name} {_words(name, old)} → {_words(name, new)}"})
        if not found:
            return
        changed = {**graph}
        for f in found:
            changed[f["node"]] = {**changed[f["node"]], "inputs": {**changed[f["node"]]["inputs"], f["input"]: f["value"]}}
        r = answer(changed)
        if r.get("fits") and (not now.get("fits") or better(r["per_clip_s"], now["per_clip_s"])):
            graph, now = changed, r
            out.extend(found)

    for at in kind("MAGI2HomeLoadModel"):
        attempt([(at, name, new) for name, new in LOADER.items()], lambda new, old: new < .98 * old)
    for at in kind("MAGI2HomeQuality"):
        if value(graph, at, "quality")[0] == "Fast":
            attempt([(at, "quality", "Good")], lambda new, old: new <= old)       # more detail in the same time
    for at in kind("MAGI2HomeAttention"):
        attempt([(at, "method", "full")], lambda new, old: new <= old)
    if not now.get("fits") and clip:
        more, now = clip(graph, now)
        out += more
    return {"set": out, "per_clip_s": now.get("per_clip_s"), "was_s": was.get("per_clip_s")}


def _words(name, value):
    return "auto" if name in LOADER and value == LOADER[name] else f"{value:g}" if isinstance(value, float) else str(value)
