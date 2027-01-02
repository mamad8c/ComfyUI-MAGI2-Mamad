"""What fits this PC: checks of the files, memory and SSD, and the choice of bits per weight."""
import contextlib
import functools
import gc
import json
import logging
import math
import os
import random
import re
import threading
import time
import zlib

import torch

from . import cu, loader as L, precision, system
from .layout import LAYERS, SHIFT
from .files import SafeFile, check_full
from .pieces import read_index
from .report import Changed
from .system import promise_left
from .trunk import layer_sizes, room_size

DESKTOP, CONTEXT = 1.5, .55                        # GB of the card counted for the desktop, and for CUDA itself in this process
DRIVER, KEEP, RAM_RESERVE = 1.25, 1.0, 4.0         # GB left alone: for the driver and its kernels, for the screen and other programs (keep_free_gb), for the system with ComfyUI
RAM_WAIT = 10.                                     # seconds: RAM that was just given back is not counted as free at once
PIECE = 393216                                     # bytes of the smallest piece of an expert, see loader.UNIT
LEAST_RAM = 100.                                   # GB of experts that 'auto' keeps in any case, if they are free: the RAM stays for the next clip, which may need more than this one
RESERVE = 3.6                                      # GB/s with which RAM is reserved, see estimate.LOCK
LASTS = 2                                          # clips for which RAM is reserved once
ROOM = 17 / 16                                     # what a head may need more than usual, as in Loader._share
FASTEST = .4                                       # of gpu_seconds(): a step of 30 s at 1280x720 takes 125 s with Mamad-Attn, where 297 are calculated in full
TEXT_FILE = 18.3                                   # GB of the text encoder's file, qwen3.5_27b_w4a8_int
TEXT_OWN = 1.                                      # GB of RAM of our own text encoder: two layers, and room
TEXT = 126                                         # text tokens assumed where the prompt should not change the settings


class SetupError(RuntimeError):
    """Something the user can fix. The message says how."""


log = logging.getLogger("MAGI-2 Home")
_told = {"run": None, "lines": []}
_silent = threading.local()


def silent(ask):
    """For what only calculates: the page asks for the time of a clip while another one runs, and a note belongs to a run."""
    @functools.wraps(ask)
    def quietly(*a, **k):
        before, _silent.on, _silent.ram = (getattr(_silent, "on", False), getattr(_silent, "ram", None)), True, None
        try:
            return ask(*a, **k)
        finally:
            _silent.on, _silent.ram = before
    return quietly


def count_on(free_gb):
    """Inside a silent() call: how much RAM may be locked is that of a PC where so many GB are free, not of this one."""
    _silent.ram = free_gb and free_gb + 6


_most = [float("inf")]


def refused(gb):
    """The system let the card use only so much RAM directly: plans ask for no more until ComfyUI starts again."""
    _most[0] = gb


def lockable_gb(share=.4):
    """share .5: what the system allows by its rules. Less: what a plan may ask for."""
    ram = getattr(_silent, "ram", None)
    return min(system.lockable_gb(share, ram), _most[0] if share < .5 and ram is None else float("inf"))


def note(text, how=None):
    """What became of a setting or an input: one line for the log, and once per run for the report. True if it is new there."""
    if getattr(_silent, "on", False):
        return False
    (how or (log.warning if isinstance(text, Changed) else log.info))("%s", text)
    try:
        from comfy_execution.utils import get_executing_context
        run = get_executing_context().prompt_id
    except Exception:                                              # another thread, or a test without ComfyUI
        run = _told["run"]
    if run != _told["run"]:
        _told.update(run=run, lines=[])
    if text in _told["lines"]:
        return False
    _told["lines"].append(text)
    return True


def changed(text):
    """As note(), for something that runs differently from what the user chose. It stands at the top of the report."""
    note(Changed(text))


def not_tested(text):
    """Nobody is stopped before trying. What our tests do not cover, or our calculation doubts, is said once per run: in the console, on the page and in the report."""
    if not note(text, lambda *a: None):
        return
    log.warning(text)
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("magi2_home_notice", {"text": text})
    except Exception:                                              # only a notice on the page
        pass


def told():
    """The lines of this run, for its report."""
    lines, _told["lines"] = _told["lines"], []
    return lines


def number(text, name, low, high):
    """'auto' -> None, otherwise a number between low and high."""
    text = str(text).strip().lower()
    if text in ("", "auto"):
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise SetupError(f"{name}: write auto, or a number from {low:g} to {high:g}, not '{text}'.")
    return value


def check_experts(source):
    """The index of the experts files: see pieces.py."""
    try:
        return read_index(source)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        why = str(e) if type(e) is ValueError else repr(e)
        raise SetupError(why if type(e) is ValueError and re.search("download|choose", why, re.I) else f"The weights in {source} cannot be read: {why.rstrip('.')}. Download them again, or choose another model in 'Load Model'.") from None


OTHERS = re.compile(r"(codes|scale|mix|table|error)_[124]bit$|^padding$")          # in the file with the whole model: not the trunk's


ZEROS = "block.layers.39.mlp.gate_up_proj.weight"                          # its last sixth, for the text, is zeros in the model itself: nothing reads the text after the last layer


def check_trunk(path):
    """The trunk's tensors, from a file of its own or from the one with the whole model."""
    from . import one_size
    try:
        from . import entropack
        if entropack.is_entropack(path):
            from .entropack_trunk import Trunk
            return Trunk(path)
        from . import latentflow
        if other := latentflow.trunk_of(path):
            return latentflow.Trunk(other)
        if one_size.is_one(path):
            return one_size.OneSizeTrunk(path)
    except ValueError as e:
        raise SetupError(str(e)) from None
    if not os.path.isfile(path):
        raise SetupError(f"The trunk file {path} is missing. Set trunk to auto in Load Model.")
    try:
        file = SafeFile(path)
    except (ValueError, KeyError, OSError) as e:
        raise SetupError(f"{path} cannot be read as a safetensors file: {e}. Delete it and download it again.") from None
    if "block.layers.0.attention.linear_qkv.weight_scale" not in file.at or "post_adapter.final_linear_video.weight" not in file.at:
        raise SetupError(f"{path} holds no 8-bit trunk of MAGI-2. It is in magi2_1-2-4bit.safetensors, or alone in magi2_trunk_int8.safetensors. Set trunk to auto in 'Load Model'.")
    if not file.complete:
        raise SetupError(f"{path} is incomplete: {os.path.getsize(path) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
    file.at = {key: place for key, place in file.at.items() if not OTHERS.search(key)}
    try:
        check_full(path, {key: (at, size * 5 // 6 if key == ZEROS else size) for key, (_, _, at, size) in file.at.items()})
    except ValueError as e:
        raise SetupError(str(e)) from None
    return file


def check_card(device):
    """There is code for NVIDIA cards only. Which of them were tested: see name_card()."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SetupError("This sampler needs an NVIDIA card. ComfyUI is running without one. If this PC has one, start ComfyUI without --cpu and install PyTorch with CUDA in ComfyUI's Python.")
    if getattr(getattr(torch, "version", None), "hip", None):        # PyTorch for AMD calls its cards cuda too
        raise SetupError("This sampler needs an NVIDIA card of the RTX 30, 40 or 50 generation. Its code cannot run on AMD cards.")


def name_card(device):
    """Says so if the kernels are not made for this card: they are compiled for the RTX 30, 40 and 50 generations, the A100, H100 and H200."""
    chip = tuple(torch.cuda.get_device_capability(device))
    if not cu.made_for(device):
        not_tested(f"The kernels are made for {cu.CARDS}, and {torch.cuda.get_device_name(device)} (chip {chip[0]}.{chip[1]}) is not one. Trying anyway.")
    if chip[0] == 12 and "sm_120" not in torch.cuda.get_arch_list():
        not_tested("This PyTorch does not know RTX 50 cards. Trying anyway. If it fails, install PyTorch for CUDA 12.8 or newer in ComfyUI's Python.")


# ---- memory

def host_gb(ram_gb, index, away_gb=0., ring=None):
    """RAM that this pack pins: the experts that stay, the ring for those on their way, the layers that do not fit on the card, and the
    side data. ram_gb is all of it but the last; less than the least it can work with counts as that. ring: GB, if plan.py chose it."""
    return max(ram_gb, away_gb + (L.HOST_SLOTS * L.slot_size(index) / 1e9 if ring is None else ring)) + L.HEADS * index["side_bytes"] / 1e9


def ring_gb(disk, index, clips=1):
    """The most that the ring takes, see split_ram()."""
    return max(L.HOST_SLOTS * L.slot_size(index) / 1e9, min(1.2 * disk * clips, 12.))


def split_ram(ram_gb, disk, index, away_gb=0., clips=1):
    """(GB for the experts that stay, GB for the ring). Between two steps the card does without experts for 1.3 s per clip, and the SSD should not
    have to stop in that time. But what the ring takes, the experts that stay lose: by calculation 1.2 s of reading per clip is about the best."""
    ram_gb = max(0., ram_gb - away_gb)
    ring = min(ring_gb(disk, index, clips), max(L.HOST_SLOTS * L.slot_size(index) / 1e9, ram_gb / 3))
    return max(0., ram_gb - ring), ring


class CardFull(SetupError):
    """This size does not fit. tokens: about how many would. plan: what choose_card() would return for the least that can be tried, line: what to say then. lack: GB that are missing."""
    def __init__(self, tokens, text, plan=(0., []), line="", lack=0.):
        super().__init__(text)
        self.tokens, self.plan, self.line, self.lack = tokens, plan, line or text, lack


def card_was_full(e):
    """Whether an error of the driver means that the card's memory ran out: without CardLimit it can be the driver, not PyTorch, that finds no room."""
    return "CUDA driver error 2 " in str(e) or "out of memory" in str(e).lower()


max_ram = None                                     # GB of RAM that this program may use in all: max_ram_gb of 'Load Model'. None: all that the PC has


def own_ram_gb():
    """RAM that this program holds. Pages of files don't count: the system takes them back when it needs them."""
    import psutil
    try:
        files = psutil.Process().memory_info().shared / 1e9
    except AttributeError:                                          # Windows does not tell them apart
        files = 0.
    return max(0., sum(used_ram_gb()) - files)


def within(free, most):
    """What is left of `free` GB if this program may use `most` in all."""
    return free if most is None else max(0., min(free, most - own_ram_gb()))


def free_ram_gb():
    """What the system can still give, or what is left of this container's limit or of max_ram_gb if that is less."""
    return within(pc_free_gb(), max_ram)


def pc_free_gb():
    """Files in the page cache count as free, because they are given back when needed."""
    import psutil
    free, box = min(psutil.virtual_memory().available, promise_left()), L.container_ram()
    return (free if box is None else min(free, box[0] - box[1] + box[2])) / 1e9


def whole_ram_gb():
    """(GB of RAM that this program can have at most, whether a container's limit sets it and not the PC)."""
    import psutil
    total, box = psutil.virtual_memory().total, L.container_ram()
    whole, container = (total / 1e9, False) if box is None or box[0] >= total else (box[0] / 1e9, True)
    return (whole, container) if max_ram is None else (min(whole, max_ram), container and whole <= max_ram)


def settled_ram_gb(check=lambda: None):
    """Free RAM once it no longer rises: two readings in a row that found no more. `check` may raise to stop."""
    end, best, calm = time.monotonic() + RAM_WAIT, free_ram_gb(), 0
    while calm < 2 and time.monotonic() < end:
        check()
        time.sleep(.1)
        free = free_ram_gb()
        calm = 0 if free > best + .1 else calm + 1
        best = free
    return best


def leave_gb(pictures, free=0.):
    """RAM that 'auto' leaves alone: for the system and ComfyUI, at least a tenth of what is free, and for the finished pictures, which are there twice when the size changes and when the video is written."""
    return max(6., .1 * free) + 2 * pictures


@functools.lru_cache(1)
def _typical():
    """The loader's table: what every head usually needs, in pieces of 384 KiB, at several mean numbers of bits."""
    with open(os.path.join(L.HERE, "rooms.json")) as f:
        return sorted((float(b), rooms) for b, rooms in json.load(f).items())


def _rooms(bits):
    """That table at this number of bits, as Loader._share reads it."""
    known = _typical()
    bits = min(max(bits, known[0][0]), known[-1][0])
    n = next(i for i, (b, _) in enumerate(known) if b >= bits)
    (low, a), (high, b) = known[max(0, n - 1)], known[n]
    part = (bits - low) / (high - low) if high != low else 0.
    return [(1 - part) * x + part * y for x, y in zip(a, b)]


@functools.lru_cache(512)
def _useful_gb(steps, most, disk, card_s, on_card):
    """See experts_gb(). steps: the bits of every step."""
    bits, floor = sorted(steps)[len(steps) // 2]
    usual = L.head_rooms(_rooms(bits), bits, floor)
    total_room = sum(usual)
    again = {}                                                                            # steps that find the pieces of the step before
    for (before, _), now in zip(steps, steps[1:]):
        if before >= .8 * now[0]:
            again[now] = again.get(now, 0) + LASTS
    needs = {(b, least): [L.padded_room(r, least) for r in L.head_rooms(_rooms(b), b, least)]
             if b > 1 else [ROOM * 256] * len(usual) for b, least in again}

    def saved(gb):
        """Seconds that this share saves."""
        if floor > 1:
            rooms = [min(most, r) for r in L.divide_rooms(usual, floor, int(gb * 1e9 / PIECE))]
        else:
            rooms = [min(most, r * gb * 1e9 / PIECE / total_room) for r in usual]
        total = 0.
        for (b, least), n in again.items():
            physical = sum(map(min, needs[b, least], rooms))
            fixed = sum(min(r, 256 * least) for r in rooms) if least > 1 else 0
            here = min(on_card + (fixed + (physical - fixed) / ROOM) * PIECE / 1e9, precision.SIZE * b)
            # Every step needs the same base pieces. Only the extra pieces can change.
            reuse = here if b == least else .9 * here + .1 * min(here, fixed * PIECE / 1e9)
            total -= n * max(card_s, (precision.SIZE * b - reuse) / disk)
        return total

    gb = LEAST_RAM
    while gb < 260 and saved(gb + 5) - saved(gb) > 5 / RESERVE:
        gb += 5
    # When the SSD limits a fixed floor, keep the full set if it fits. Every following
    # step uses exactly those same pieces. Card regions hold whole heads, and auto_ram
    # rounds the total down to a whole GB after adding the ring and offloaded layers.
    if gb > LEAST_RAM and floor > 1 and all(b == m == floor for b, m in steps):
        head = 256 * floor * PIECE / 1e9
        gb = max(LEAST_RAM, (len(usual) - int(on_card / head)) * head + 1.)
    return gb


def experts_gb(index, tokens, disk, bits=None, quality="balanced", slow=1., levels=None, least=1, clips=1, on_card=0.):
    """GB of experts in RAM up to which 'auto' goes. More than what one step needs is never read from there: the loader drops what the next step does not use. That is 58 GB per bit
    (92 GB at 1.58 bits, 232 at 4), and a little more, because heads differ. It ends earlier where the card sets the pace, or where reserving 5 GB more takes longer than they save.
    Checked with the choices of a real clip of 16 steps, replayed for other sizes: at 1.58 bits it reads 498 GB with 70 GB in RAM, 173 with 100, 166 with 115 and with 160. At 2.25 bits 298 with 130, 246 with 140,
    238 with 165. At 4 bits 1,614 with 140, 571 with 210, 294 with 245.
    bits: of every step, None or "rise". least: the fewest bits of an expert. on_card: GB of experts that stay there."""
    if "gb" in index:                                                                     # a file with the same bits for every expert: each step needs all of it
        return max(LEAST_RAM, 1.02 * index["gb"] - on_card)
    if bits in (None, "rise"):
        bits = choose_bits(tokens, disk, precision.SIZE * 4, quality, slow, levels or [1., 0.], bits == "rise", clips)
    top = max(float(b) for b in index["levels"])
    steps = tuple((round(min(max(b, least), top), 2), min(least, top)) for b in bits)
    return _useful_gb(steps, L.slot_size(index) / PIECE, disk, FASTEST * slow * clips * gpu_seconds(tokens), on_card)


def auto_ram(index, free, held=0., pictures=0., experts=140., away_gb=0., disk=10., clips=1):
    """ram_gb for this PC: what is free, with what this node holds already, but not more than the clip can use: `experts`, see experts_gb(), the ring and the layers that wait in RAM."""
    side, most = L.HEADS * index["side_bytes"] / 1e9, experts + away_gb + ring_gb(disk, index, clips)
    return float(max(0, int(min(free + held - leave_gb(pictures, free + held) - side, lockable_gb() - side, most))))


def ram_there(ram_gb, index):
    """A typed ram_gb, or None for auto if this PC has less RAM than that, as with a workflow from a larger PC."""
    return None if ram_gb is not None and host_gb(ram_gb, index) > whole_ram_gb()[0] else ram_gb


def ram_line(typed, ram_gb, index, away_gb=0.):
    """What the report says when ram_there() took auto instead."""
    whole, used = whole_ram_gb()[0], host_gb(ram_gb, index, away_gb)
    return f"ram_gb {typed:g}: {'this PC has' if max_ram is None else 'max_ram_gb allows'} {whole:.0f} GB, " + (f"{used:.0f} are used." if used <= whole else f"and this clip needs {used:.0f}. Trying anyway.")


def check_ram(ram_gb, index, away_gb=0., auto=False, check=lambda: None, ring=None):
    need, free, end = host_gb(ram_gb, index, away_gb, ring), free_ram_gb(), time.monotonic() + RAM_WAIT
    if need > lockable_gb(.5):
        shrinks = not auto and ram_gb >= need - lockable_gb(.45)
        not_tested(f"Windows lets the card use about half of the RAM directly, here {lockable_gb(.5):.0f} GB, and this needs {need:.0f} GB. Trying anyway"
                   + (", with less if Windows refuses." if shrinks else ". If it fails: make the clip smaller or shorter."))
    while need + RAM_RESERVE > free and time.monotonic() < end:                 # the last clip's RAM may still be on its way back
        check()
        gc.collect()
        time.sleep(.25)
        free = free_ram_gb()
    if need + RAM_RESERVE > free:
        least, fits = host_gb(0., index, away_gb), int(ram_gb - (need + RAM_RESERVE - free))
        hint = f"Set 'ram_gb' to {fits} or less, or close other programs." if fits >= 0 and not auto and least + RAM_RESERVE <= free else \
            "Close other programs, or make the clip smaller or shorter."
        if away_gb:
            hint = f"{away_gb:.0f} GB of it are layers that do not fit on the card. " + hint
        if max_ram is not None and pc_free_gb() > free + .5:
            hint = f"max_ram_gb is {max_ram:g}: raise it, or make the clip smaller or shorter."
        not_tested(f"By our calculation there is not enough free RAM: this needs {need:.0f} GB and leaves {RAM_RESERVE:.0f} GB for the rest, but only {free:.0f} GB is free. Trying anyway. "
                   f"If ComfyUI closes without a message, the RAM was full. {hint}")


def ahead_now(wish, ram_gb, index, away_gb, held=0., free=None, text_gb=TEXT_FILE):
    """(reserve the RAM and read while the text is encoded?, why). On a PC with 30 GB, encoding took 81 to 130 s with both at once, when the encoder's file went through the RAM.
    text_gb: what the text encoder takes. TEXT_OWN for ours, see alisson.own_encoder()."""
    if wish != "auto":
        return wish == "on", "set by you"
    free, need = (free_ram_gb() if free is None else free) + held, host_gb(ram_gb, index, away_gb) + text_gb + RAM_RESERVE
    return free >= need, f"chosen automatically: {free:.0f} GB of RAM free, {need:.0f} GB needed for both at once"


def used_ram_gb():
    """This process's real memory: what the system counts (it includes our pinned memory), and what torch has pinned besides."""
    import psutil
    rss = psutil.Process().memory_info().rss
    try:
        torch_pinned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)
    except (AttributeError, RuntimeError):
        torch_pinned = 0
    return rss / 1e9, torch_pinned / 1e9


def work_gb(tokens, clips=1):
    """Card memory of one step besides the trunk and the experts. Counted from every tensor that the model asks for, at 16 sizes up to 343,000 tokens.
    Every further clip keeps its streams, the results of two branches and the input of the experts there: counted from their shapes, not measured."""
    return .95 + (116e3 + 93e3 * (clips - 1)) * tokens / 1e9


def parts_gb(tokens, piece, waiting=0, stream_int10=None):
    """work_gb for a clip that is computed in pieces (parts.py), with the streams of `waiting` tokens in RAM. Counted from every tensor that the model asks for."""
    if stream_int10 is None:
        from . import stream_int10 as S10
        stream_int10 = S10.mode() == "on"
    per = 31.104e3 if stream_int10 else 49.2e3
    streams, visit = per * (tokens - waiting), 49.2e3 * piece if (waiting or stream_int10) else 0
    return max(1.04e9 + 18.1e3 * tokens + streams + 23e3 * piece,                            # experts
               .1e9 + 16.1e3 * tokens + streams + 24e3 * piece + visit,                       # attention
               1.15e9 + streams + visit) / 1e9                                                # the end of a step


def by_hand(piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto"):
    """The three boxes of 'MAGI-2 Home Load Model' about long clips, as session.OPTIONS has them. None: chosen by plan.py."""
    return dict(piece=None if not piece_tokens else 0 if piece_tokens < 0 else max(128, round(piece_tokens / 128) * 128), waiting=None if waiting_tokens < 0 else waiting_tokens,
                disk={"off": False, "more": "more"}.get(trunk_from_ssd))


def together_tokens(tokens, clips):
    """The tokens of clips that share every layer, counted as work_gb does. What the pool holds and how it grows is taken to follow them: assumed, not measured."""
    return tokens * (1 + .8 * (clips - 1))


def fragments_gb(tokens):
    """What PyTorch's pool holds beside the memory in use, right after it was emptied. Measured: 0.6 GB at 30,800 tokens; the rest is a margin."""
    return max(1.5, .5 + 20e3 * tokens / 1e9)


class Spare:
    """Called after every layer: keeps `keep` GB of the card free during a clip. ComfyUI starts PyTorch with cudaMallocAsync. That pool keeps
    freed memory, takes more beside it, and heeds no limit (see CardLimit) until the card is full. It grows by at most 36 KB per token in a layer
    where the sizes change, and by 23 in the others (measured), so it is emptied before the next layer could take what should stay free. That
    takes 0.02 to 0.14 s, about once per step. Between two emptyings the pool only grows: what is free after a layer is also the least in it."""
    def __init__(self, device, keep, tokens):
        self.device, self.keep, self.tokens, self.least, self.times, self.seconds = device, keep * 1e9, tokens, 1 << 60, 0, 0.

    def __call__(self, layer):
        free, following = torch.cuda.mem_get_info(self.device)[0], (layer + 1) % LAYERS
        self.least = min(self.least, free)
        growth = (40e3 if following < 3 or following > LAYERS - 3 else 25e3) * self.tokens
        if free < self.keep + growth and torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device) > 3e8:
            start = time.perf_counter()
            torch.cuda.empty_cache()
            self.times, self.seconds = self.times + 1, self.seconds + time.perf_counter() - start


@functools.lru_cache(8)
def _plans(sizes):
    """Every way to divide the trunk: (GB that stay on the card, GB of room for the others, those layers)."""
    large = [i for i, n in enumerate(sizes) if n > 2 * min(sizes)]                      # the first two and the last two
    small = [i for i in range(LAYERS) if i not in large]
    plans = []
    for a in range(len(large) + 1):
        for b in range(len(small) + 1):
            stay = {*large[:a], *(small[(2 * n + 1) * len(small) // (2 * b)] for n in range(b))}          # evenly spread: time to bring the others
            away = [i for i in range(LAYERS) if i not in stay]
            plans.append((sum(sizes[i] for i in stay) / 1e9, room_size(sizes, away) / 1e9, away))
    return plans


def choose_card(asked, tokens, file, index, device, extra=0., layers=None, keep=None, clips=1, spare=KEEP, card=None, parts=None):
    """(GB of the card for experts that stay there, layers that wait in RAM), after a safe margin. The trunk comes first: what the card
    cannot hold of it takes RAM from the experts. layers: how many stay on the card, None = as many as fit.
    keep: the layers that wait in RAM now. A small gain is not worth reading everything again. spare: GB that stay free, see Spare.
    card: (free, total) GB of a card to plan for, None = this one. parts: (piece, waiting) of a clip in pieces, see parts_gb."""
    fragments = fragments_gb(together_tokens(tokens, clips)) if not parts else 1.5
    (free, total), sizes = card or (x / 1e9 for x in torch.cuda.mem_get_info(device)), layer_sizes(file)
    if asked is None and layers is None:
        free = min(free, total - DESKTOP - CONTEXT)                                     # a desktop that takes little now may take more during the clip
    rest = .03 + L.CARD_SLOTS * L.slot_size(index) / 1e9 + (parts_gb(tokens * clips, *parts) if parts else work_gb(tokens, clips)) + DRIVER + spare + fragments + extra
    plans = _plans(tuple(sizes))
    if layers is not None:
        plans = [p for p in plans if LAYERS - len(p[2]) == layers]
    room = free - rest - (asked or 0)
    fits = [p for p in plans if p[0] + p[1] <= room] or [p for p in plans if (layers is not None or asked) and p[0] + p[1] <= room + fragments]      # typed values may use the reserve, but only if nothing fits beside it
    if not fits:
        least = min(plans, key=lambda p: p[0] + p[1])
        need = rest + (asked or 0) + least[0] + least[1]
        raise CardFull(tokens - (need - free) / 136e-6, f"Not enough free memory on the card: this size needs {need:.1f} GB and {free:.1f} GB is free. Close other programs that use the card, or choose a smaller or shorter clip"
                         + (f", or lower keep_free_gb ({spare:g})" if spare > KEEP else "")
                         + (", or set trunk_layers to -1." if layers is not None else "."),
                       (float(asked or 0), least[2]), f"By our calculation this needs {need:.1f} GB of the card, and {free:.1f} GB is free. Trying anyway.", need - free)
    stay, moving, away = max(fits, key=lambda p: (p[0], -p[1]))
    stay, moving, away = next((p for p in fits if p[2] == keep and p[0] > stay - 3), (stay, moving, away))
    return (max(0., int((room - stay - moving) * 2) / 2) if asked is None else asked), away


class CardLimit:
    """While it is open, PyTorch leaves DRIVER + spare GB of the card free: kernels are loaded beside its own memory. It gives its spare blocks
    back when it reaches the limit, instead of taking the last GB from the driver, the desktop or another program."""
    def __init__(self, device, spare=KEEP):
        self.device, self.spare = torch.device("cuda", torch.cuda.current_device()) if str(device) == "cuda" else device, spare      # PyTorch's limit wants a number

    def __enter__(self):
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        limit = free + torch.cuda.memory_reserved(self.device) - (DRIVER + self.spare) * 1e9
        get = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        self.before = min(1., get(self.device)) if get else 1.       # never set before: PyTorch answers with a huge number
        torch.cuda.set_per_process_memory_fraction(min(self.before, max(0., limit / total)), self.device)

    def __exit__(self, *error):
        torch.cuda.set_per_process_memory_fraction(self.before, self.device)


# ---- the SSD, and the bits per weight it can keep up with

_speeds, _days = {}, {}                             # by path. _days: when a speed from an earlier session was measured
speeds_file = None                                 # where they are remembered, set by nodes.py


def _experts_file(index):
    path = L.biggest(index)
    return path, f"{zlib.crc32(path.encode()):08x}"                  # the file with the speeds holds no file names


def _remembered():
    try:
        with open(speeds_file, encoding="utf-8") as f:
            found = json.load(f)
        return {k: v for k, v in found.items() if isinstance(v["gb_s"], (int, float)) and 0 < v["gb_s"] < 1000 and isinstance(v["day"], str)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):       # not there yet, or damaged: measured again
        return {}


def _remember(speeds):
    try:
        os.makedirs(os.path.dirname(speeds_file), exist_ok=True)
        with open(speeds_file + ".new", "w", encoding="utf-8") as f:
            json.dump(speeds, f)
        system.replace(speeds_file + ".new", speeds_file)
    except (OSError, TypeError):
        pass                                                         # then it is measured in the next session


def speed_known(index):
    """Whether nothing has to be tested for this file."""
    try:
        path, name = _experts_file(index)
    except (OSError, KeyError, TypeError, ValueError):               # no file behind it
        return True
    return path in _speeds or _way(_remembered().get(name)) is not None


def _way(known):
    """The way to read that was found with a remembered speed. None: it is from a version that didn't look for one, so the SSD is tested again."""
    way = (known or {}).get("way")
    return tuple(way) if isinstance(way, list) and len(way) == 3 and all(isinstance(x, int) and x >= (i < 2) for i, x in enumerate(way)) else None


def speed_day(index):
    """The day on which the speed in use was measured, if that was in an earlier session."""
    return _days.get(_experts_file(index)[0]) if _days else None


def forget_speed(index):
    """The next disk_speed() measures."""
    path, name = _experts_file(index)
    _speeds.pop(path, None)
    _days.pop(path, None)
    L.ways.pop(path, None)
    known = _remembered()
    if known.pop(name, None):
        _remember(known)


def doubt_speed(index, used, seconds, waited, read, asked):
    """After the first step: was the measured speed wrong by more than 15%? -> a line that says so, or None. The step took `seconds`, of them `waited` for the SSD, and read `read` bytes; `asked`: with those of the
    next step that were already on their way. used: the speed that the clip was planned with; one that the user typed stays. An SSD that was busy, or a cloud disk that wakes up slowly, can be measured far too low.
    If it read faster than that, the next clip is planned with what it gave. If it was slower, and measured in an earlier session, the next clip measures again. A card that did not wait says nothing about that."""
    if seconds <= 0 or used not in _speeds.values():
        return None
    path, name = _experts_file(index)
    whole = ONE_SSD if "gb" in index else 1.
    least, most, day = read / seconds / 1e9 / whole, asked / seconds / 1e9 / whole, speed_day(index)
    if least > 1.15 * used:
        _speeds[path] = least
        _days.pop(path, None)
        _remember({**_remembered(), name: {"gb_s": round(least, 3), "day": time.strftime("%Y-%m-%d"), "way": list(L.ways.get(path, L.WAY))}})
        return f"The SSD is faster than measured: it gave {least * whole:.1f} GB/s in the first step, not {used * whole:.1f}. So the time announced for this clip is too long. The next clip is planned with the new speed."
    if day is None or most >= .85 * used or waited < .25 * seconds:
        return None
    forget_speed(index)
    return f"In the first step the SSD gave about {most * whole:.1f} GB/s, not the {used * whole:.1f} GB/s measured on {day}. The next clip measures it again."


def half_slot(speed):
    """One more piece of advice for a slow SSD. Below 0.9 GB/s it is more likely a SATA SSD or a hard disk."""
    return " If it is an NVMe SSD, its slot may run at half speed: look for x4 in the BIOS." if .9 <= speed <= 2.4 else ""


ONE_SSD = 1.15                                     # times faster than small pieces at random places: files with the same bits for every expert, which are read in order. One clip: 113.9 GB in 11.2 s, test 8.85 GB/s (C, 640 x 368)
MB = 1 << 20
WAYS = [L.WAY, (16, 4 * MB, 0), (64, MB, 0), (16, 2 * MB, 0), (8, MB, 0)]                     # see loader.WAY. Most first: what a server's disks like. With many bytes on their way, some drives become slower
if system.WINDOWS:
    WAYS.append((12, 4 * MB, 24))                 # twice as many handles as threads: hardly any read waits for the one before it


def _reading(lib, files, memory, way, at, seconds):
    """(GB/s, where it ended) of reading the file in order from `at`, in this way, with two batches on their way as the loader does."""
    size, part = os.path.getsize(files[0][0]), way[1]
    reads, n = L.Reads(lib, [files[0][1]], way[0], more=[fd for _, fd in files[1:1 + way[2]]]), max(way[0], 32 * MB // part)
    reads.ending = True                                                # a read that fails is not tried again: the way is left out

    def batch():
        nonlocal at
        if at + n * part > size:
            at = 0
        sent = reads.submit([(at + j * part, part, memory.address + j * part) for j in range(n)])
        at += sent
        return sent
    try:
        batch(), batch()
        reads.wait()
        begin, total = time.perf_counter(), 0
        while time.perf_counter() - begin < seconds:
            total += batch()
            reads.wait()
        return total / (time.perf_counter() - begin) / 1e9, at
    finally:
        reads.drain()


def _fastest(lib, files, memory):
    """(way, {way: GB/s}) for this file. Today's way stays unless another one is more than 5% faster."""
    found, size = {}, os.path.getsize(files[0][0])
    with contextlib.suppress(OSError):
        for _ in range(max(w[2] for w in WAYS)):
            files.append((files[0][0], L.open_direct(files[0][0], True)[0]))
    at = random.randrange(size // (4 * MB)) * 4 * MB
    _, at = _reading(lib, files, memory, L.WAY, at, .1)                # wakes the disk
    for way in WAYS:
        try:
            found[way], at = _reading(lib, files, memory, way, at, .3)
        except OSError:
            if way == L.WAY:
                raise
            continue
        if found[L.WAY] < 1.2:                                         # a SATA SSD or a hard disk: all ways are alike
            break
    top = max(found, key=found.get)
    return top if found[top] > 1.05 * found[L.WAY] else L.WAY, found


def shown(index, speed, typed=None):
    """The SSD's speed with this file, as people see it in their system's monitor."""
    return speed if typed or "gb" not in index else speed * ONE_SSD


def find_way(index):
    """For a speed that the user typed: it stays, and the SSD is still read in its fastest way."""
    try:
        disk_speed(index)
    except (OSError, ValueError, KeyError, TypeError):
        pass


def _small_pieces(lib, file, memory, way, seconds):
    """GB/s of direct reads of 768 KB at random places, as the loader does them with more than one kind of bits."""
    piece = 2 * L.UNIT
    places, reads, half, total = os.path.getsize(file[0]) // piece, L.Reads(lib, [file[1]], L.THREADS, way[0] * way[1]), 128, 0

    def batch(i):
        return reads.submit([(random.randrange(places) * piece, piece, memory.address + (i % 2 * half + j) * piece) for j in range(half)])
    try:
        batch(0)                                                       # wakes the disk, and keeps two batches on their way as the loader does
        batch(1)
        reads.wait()
        t, i = time.perf_counter(), 2
        while time.perf_counter() - t < seconds:
            batch(i)
            reads.wait()
            total += half * piece
            i += 1
        return total / (time.perf_counter() - t) / 1e9
    finally:
        reads.drain()


def disk_speed(index, seconds=1.2):
    """GB/s of the SSD with the experts. It is read in several ways for a moment, and the loader takes the fastest, see WAYS and loader.ways. Measured once, then remembered, see doubt_speed()."""
    path, name = _experts_file(index)
    known = {} if path in _speeds else _remembered().get(name)
    if _way(known):
        _speeds[path], _days[path], L.ways[path] = known["gb_s"], known["day"], _way(known)
    if path not in _speeds:
        lib, files, found, best = L.library(), [], {}, L.WAY
        memory = L.Memory(max(w[0] * w[1] for w in WAYS), "cpu")
        try:
            files.append((path, L.open_direct(path)[0]))
            if os.path.getsize(path) >= 1e9:
                best, found = _fastest(lib, files, memory)
                logging.getLogger("MAGI-2 Home").info("SSD test, reads at once x size: %s. The nodes use the fastest way: %d x %d MB.",
                                                      ", ".join(f"{n} x {part // MB} MB{' (own handles)' if handles else ''} {v:.1f} GB/s" for (n, part, handles), v in found.items()), best[0], best[1] // MB)
            _speeds[path] = found[best] / ONE_SSD if "gb" in index and found else _small_pieces(lib, files[0], memory, best, seconds)
            L.ways[path] = best
            _remember({**_remembered(), name: {"gb_s": round(_speeds[path], 3), "day": time.strftime("%Y-%m-%d"), "way": list(best)}})
        finally:
            memory.close()
            for _, fd in files:
                L.close_file(fd)
    return _speeds[path]


def slower(device, processors=None):
    """How many times slower than the RTX 5090 this card should be, from its number of processors. Fits the RTX PRO 4500 (82): 14.8 s per step where the
    RTX 5090 (170) takes 7.0. The RTX PRO 4000 (70) needs 1.3 times as long as this says, older cards up to twice as long."""
    return max(1., 170 / (processors or torch.cuda.get_device_properties(device).multi_processor_count))


def gpu_seconds(tokens):
    """The card's own work per step on an RTX 5090. Attention grows with the square: 2.4 s at 30,800 tokens, 297 s at 343,352. The rest is linear:
    4.6 s and 47 s. Measured whole: 7.0 s at 30,814 tokens (jobs/log/00_R_1e2_N_ksampler.log, steps 7 to 16, where the card sets the pace)."""
    n = tokens / 30814
    return .4 + 4.2 * n + 2.4 * n * n


LEAST = 1.4                                                        # with 1.25 after the first step, a person in the background turned into another
QUALITY = {"fast": LEAST, "balanced": 1.58, "best": 2.25, "full": 4.}             # bits per weight


def few_bits(steps):
    """What to say about a plan with fewer bits than we would choose, or None."""
    if isinstance(steps, list) and min(steps[1:], default=4) < LEAST:
        return f"Below {LEAST} bits after the first step, people in the background changed in our tests."


def _plan(text):
    """'1*1+2.25*15' -> its 16 numbers. [] if it cannot be read."""
    try:
        return [b for b, n in ((float(b), int(n or 1)) for b, _, n in (p.partition("*") for p in text.replace(",", ".").split("+"))) for _ in range(n)]
    except ValueError:
        return []


def _for_clip(plan, count, text):
    """A plan of bits for a clip with this many steps, each from 1 to 4. What had to be changed is said."""
    longer = (plan + plan[-1:] * count)[:count]
    fitted = [min(4., max(1., b)) for b in longer]
    if len(plan) != count:
        changed(f"bits: {text} has {len(plan)} entries, and the clip has {count} steps. " + (f"The first {count} count." if len(plan) > count else "The last one counts for the rest."))
    if fitted != longer:
        changed(f"bits: {text} goes beyond 1 to 4. The nearest of these is used.")
    return fitted


def bits_per_pass(text, levels, passes):
    """A plan with one entry per step, for a sampler that asks the model more often. levels: of every step. passes: of every time it asks. Each gets the entry of the step that is as noisy."""
    typed = str(text).strip().lower().lstrip("e")
    plan = _plan(typed) if "*" in typed or "+" in typed else []
    if not plan or len(plan) == len(passes):
        return text
    plan = _for_clip(plan, len(levels), typed)
    return "+".join(f"{plan[max(0, sum(level >= p - 1e-5 for level in levels) - 1)]:g}" for p in passes)


def fixed_bits(text, count=16, start=1.):
    """'auto' -> None, 'rise' -> 'rise'. '2.25' -> 1 bit in the first step, then 2.25. '1*1+2.25*15' -> just that. start: the first noise level. A clip that goes on
    from the middle has no step that hardly moves it."""
    text = str(text).strip().lower().lstrip("e")
    if text in ("", "auto"):
        return None
    if text == "rise":
        return text
    steps = _plan(text)
    if steps and "+" not in text and "*" not in text:
        steps = [1. if start > .97 else steps[0]] + steps * (count - 1)
    if not steps or not all(math.isfinite(b) for b in steps):
        raise SetupError(f"bits: write auto, rise, a number from 1 to 4, or a plan for the {count} steps like 1*1+2.25*{count - 1}, not '{text}'.")
    return _for_clip(steps, count, text)


def least_bits(wish, levels, loras, typed=False, shift=SHIFT):
    """The fewest bits that an expert may get, for every step. wish: 1, 2 or 4, one number per step, or None for auto: 2 in steps with a LoRA for the picture if there are few, otherwise 1.
    There, experts at 1 bit left coloured streaks and ghost letters in the clip. typed: the user wrote the bits himself, auto leaves them alone.
    levels: the video's noise levels. Few steps are large ones, whatever their number: a sampler may call the model twice per step."""
    even = [v / (shift - (shift - 1) * v) for v in levels]
    if wish is None:
        from .when import pictured, working
        wish = [2 if on else 1 for on in working(pictured(loras), levels)] if not typed and max(a - b for a, b in zip(even, even[1:])) > 1 / 9.5 else 1
    return list(wish) if isinstance(wish, (list, tuple)) else [wish] * (len(levels) - 1)


def choose_bits(tokens, disk, kept_gb, quality, slow, levels, rise=False, clips=1):
    """The same on every PC, so that a seed gives the same clip; only rise adds what the SSD can bring while the card works. levels: the video's noise levels. 1 bit in the first step if it hardly moves the clip, then the same number in all others. A plan with few bits early and many at the
    end looked better by calculation, but in a finished clip it broke the movement of a body."""
    if quality == "full":                                                               # also in the first step
        return [QUALITY["full"]] * (len(levels) - 1)
    bits = max(QUALITY[quality], precision.free(kept_gb, disk, slow * clips * gpu_seconds(tokens))) if rise else QUALITY[quality]
    n = next(i for i, level in enumerate(levels) if level != levels[0])                 # with cfg, two passes share the first level
    return [1. if levels[n] > .97 else bits] * n + [bits] * (len(levels) - 1 - n)
