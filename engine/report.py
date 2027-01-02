"""What a clip used and what was chosen for it: as text for the 'report' output of the sampler, and as one line in a file for the time estimate."""
import json
import os
import re
import time

VERSION = "2.9.14"                                # as in pyproject.toml
parts = dict(text_seconds=None, file=None)       # what the text encoder took since the last clip; where the last clip's timings went, None if keep_timings is off


class Changed(str):
    """A note about something that ran differently from what the user chose. It stands at the top of the report."""


def add(text, lines):
    """The report with more notes. lines: some of them may be Changed."""
    if not lines:
        return text
    head, *rest = text.split("\n")
    return "\n".join([head, *(f"CHANGED: {line}" for line in lines if isinstance(line, Changed)), *rest, *(f"Note: {line}" for line in lines if not isinstance(line, Changed))])


def keep(r, file, **more):
    """Adds one line of JSON to the file. No prompt, no seed, no file names."""
    os.makedirs(os.path.dirname(file), exist_ok=True)
    short = lambda x: round(x, 3) if isinstance(x, float) else [short(y) for y in x] if isinstance(x, (list, tuple)) else x
    line = {"version": 1, "nodes": VERSION, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **more, **{k: short(v) for k, v in r.items() if k not in ("seed", "notes", "which", "numbers", "plan", "lora_strengths")}}
    with open(file, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def small_first(r):
    some = r.get("small") or []
    sizes = [f"{s['width']} x {s['height']} in step{f's {a + 1} to' if s['steps'] > a + 1 else ''} {s['steps']}" for a, s in zip([0] + [s["steps"] for s in some], some)]
    return ", ".join(sizes) + ", then " if some else ""


def hardware(r):
    """Short labels only. The model's path, GPU identifiers and LoRA names stay private."""
    gpu = "unknown"
    try:
        import torch
        card = torch.cuda.get_device_properties(torch.cuda.current_device())
        match = re.search(r"\b((?:RTX|GTX) (?:PRO |A)?[0-9]{3,4}(?: Ti)?(?: SUPER)?(?: Laptop)?|[ABHLT][0-9]{1,3}S?)\b", card.name)
        gpu = f"{match[1] if match else 'unknown'} ({-(-card.total_memory // 2 ** 30)} GB)"          # as it is sold: the driver keeps a little of it
    except (ImportError, AttributeError, RuntimeError, AssertionError):
        pass  # a report can also be rendered away from the card
    weights = "1-2-4 bit"
    if r["asked_bits"] == "file":
        bits = round(r["rows"][0][0], 2) if r["rows"] else 0
        weights = {4: "4 bit", 2: "QTIP 2 bit", 1.58: "QTIP 1.5 Mix"}.get(bits, "fixed")
    attention = r.get("attention") or "full"
    if attention not in ("full", "mamad", "sol", "spark", "spark adaptive", "flash (exact)", "sageattention 2 (8-bit)", "sageattention 3 (4-bit)", "kitchen (8-bit)"):
        attention = "unknown"
    strengths = r.get("lora_strengths")
    lora = "unknown"
    if isinstance(strengths, (tuple, list)) and all(type(y) in (float, int) and -100 <= y <= 100 for x in strengths for y in (x if isinstance(x, tuple) else [x])):
        number = lambda x: f"{x:.3f}".rstrip("0").rstrip(".")
        values = ", ".join(number(x) if not isinstance(x, tuple) else f"{number(x[0])} (sound {number(x[1])})" if x[0] else f"{number(x[1])} for the sound" for x in strengths if x)
        lora = values or "off"
    return f"GPU: {gpu}. Weights: {weights}. Attention: {attention}. LoRA: {lora}."


def text(r):
    """r: one of Session.reports, for the clips that were computed together."""
    n, total = len(r["seed"]), sum(row[2] for row in r["rows"])
    seeds = f"seed {r['seed'][0]}" if n == 1 else f"{n} clips at once"
    more = f" ({r['ref_tokens']} of them from the references)" if r.get("ref_tokens") else ""
    lines = [f"ComfyUI-MAGI2-Mamad {VERSION}", *(f"CHANGED: {note}" for note in r["notes"] if isinstance(note, Changed)),
             hardware(r), f"{r['which']}{small_first(r)}{r['width']} x {r['height']}, {r['frames']} frames computed, at {r['fps']:g} per second, {r['tokens']} tokens{more}, {seeds}",
             *([f"Clip {number}: seed {seed}, {total / n:.0f} s of the {total:.0f} s that the steps took" for number, seed in zip(r.get("numbers", range(1, n + 1)), r["seed"])] if n > 1 else []), "",
             "step   bits   read      time     card waited for the SSD"]
    for i, (bits, read, seconds, waited) in enumerate(r["rows"]):
        lines.append(f"{i + 1:>4}   {bits:.2f}   {read:>5.1f} GB   {seconds:>5.1f} s   {waited:>5.1f} s")
    if r.get("small"):
        took, at, all_ = lambda rows: f"{sum(row[2] for row in rows):.0f} s", 0, r["small"]
        which = lambda a, b: f"{a} to {b}" if b > a else f"{a}"
        lines.append("")
        for i, s in enumerate(all_):
            larger = all_[i + 1] if i + 1 < len(all_) else r
            lines.append(f"Small steps: {which(at + 1, s['steps'])} at {s['width']} x {s['height']}, {s['tokens']} tokens, {took(r['rows'][at:s['steps']])}. Change to {larger['width']} x {larger['height']}: {s['change_seconds']:.0f} s"
                         f"{'' if s['stayed'] else ', with the model off the card'}.")
            at = s["steps"]
        lines[-1] += f" Step{'s' if len(r['rows']) > at + 1 else ''} {which(at + 1, len(r['rows']))}: {took(r['rows'][at:])}"
    auto = lambda chosen: "chosen automatically" if chosen else "set by you"
    ram = [f"{r['stay']:.1f} GB of experts", f"{r['ring']:.1f} GB for experts on their way", f"{r['side']:.1f} GB of tables"]
    if r["layers_in_ram"]:
        more = r.get("layers_from_ssd")
        ram.append(f"{r['away_gb']:.1f} GB for {r['layers_in_ram']} layers of the trunk" + (f" and for bringing {more} more from the SSD in every step" if more else ""))
    lines += ["", *([f"Plan: {r['plan']}"] if r.get("plan") else []), f"Loading: {r['load_seconds']:.1f} s. Steps: {sum(row[2] for row in r['rows']):.1f} s.", "",
              f"Bits per weight: {r['chosen']} ({ {None: 'from quality', 'file': 'fixed by the model file', 'rise': 'from the speed of the SSD'}.get(r['asked_bits'], 'set by you')}{'' if r['asked_bits'] == 'file' else '; settings: quality, bits'})",
              f"RAM: {r['ram_whole'][0]:.1f} GB, {'set by max_ram_gb' if r.get('max_ram') else 'limit of this container' if r['ram_whole'][1] else 'all of this PC'}. For this clip: {', '.join(ram)} ({auto(r['auto_ram'])}; setting: ram_gb)",
              f"Card: {r['layers'] - r['layers_in_ram'] - r.get('layers_from_ssd', 0)} of {r['layers']} trunk layers ({auto(r['auto_layers'])}; setting: trunk_layers) and {r['card_gb']:g} GB of experts "
              f"({auto(r['auto_card'])}; setting: card_gb)",
              f"Card memory: PyTorch took {r['card_taken_gb']:.1f} GB, at least {r['card_least_free_gb']:.2f} GB stayed free (goal: {r['keep_free_gb']:g} GB; setting: keep_free_gb). "
              f"Its pool was emptied {r['emptied']} times, {r['emptied_seconds']:.1f} s in all",
              *([f"Pieces: {r['waiting_gb']:.1f} GB of the clip waited in RAM, and bringing it took {r['copy_seconds']:.1f} s of the last step" + (f". The card's memory ran out {r['repeated']} times, and each time only that part was computed again" if r["repeated"] else "")] if r.get("piece") else []),
              f"Kernels: for {r['kernels']} (chosen by the card; no setting, because each version runs only on its own cards)",
              f"Threads: {r['torch_threads'][0]} for PyTorch on the processor ({'limit of this container' if r['torch_threads'][1] else 'as PyTorch has it'})",
              f"SSD: {r.get('disk_seen', r['disk']):.1f} GB/s ({'set by you' if not r['auto_disk'] else 'measured on ' + str(r['disk_day']) + ' and remembered' if r.get('disk_day') else 'measured now'}; setting: ssd_gb_s), {r['threads']} reads {f'''of {r['part'] >> 20} MB ''' if r.get('part') else ''}at once{', each with a handle of its own' if r.get('handles') else ''} (the fastest way in the test, no setting)"
              + ("" if r["direct"] else ". They go through the file cache, because this file system offers no direct reads"),
              *(["Reader: Python threads, because the ready-made library does not load here and gcc could not build it. It can be slower"] if r["reader"] == "python" else []),
              *([f"Reference pictures: {r['ref_pictures']}, shown to the text encoder at about 1 megapixel at most (no setting)"] if r.get("ref_pictures") else []),
              f"Reading ahead while the text is encoded: {'yes' if r['read_ahead'][0] else 'no'} ({r['read_ahead'][1]}; setting: read_ahead)"]
    if any(abs(row[0] - bits) > .05 for row, bits in zip(r["rows"][1:2], r["budget"][1:2])):
        lines.append("Step 2 is planned before the last layers of step 1 are done, so its bits differ a little from the plan. This depends on the clip, not on the PC.")
    if r["tries"]:
        lines.append(f"The card's memory ran out {r['tries']} times: started again with a smaller share for the experts (setting: retries)")
    return "\n".join(lines + [f"Note: {note}" for note in r["notes"] if not isinstance(note, Changed)])
