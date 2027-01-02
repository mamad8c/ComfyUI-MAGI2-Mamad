"""The time estimate: no card and no model file needed. python tests/test_estimate.py"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

from engine import estimate as E, settings as S


def never(*a, **k):
    raise AssertionError("the estimate touched the card")


torch.cuda.mem_get_info = torch.cuda.init = never
SMALL = dict(card="RTX 5090", card_free_gb=23.7, ram_free_gb=28, ssd_gb_s=3.6)          # 24 GB card, 32 GB of RAM
ask = lambda clip={}, **pc: E.estimate({"clip": clip, "pc": {**SMALL, **pc}})
total = lambda *a, **k: ask(*a, **k)["total_s"]

a = ask()
json.dumps(a)
assert a["fits"] and a["low_s"] < a["per_clip_s"] < a["high_s"] and abs(sum(p["s"] for p in a["parts"]) - a["total_s"]) < .5
assert [p["key"] for p in a["parts"]] == ["load", "text", "steps", "decode", "save"] and a["pace"] == "ssd"
two, four = ({p["key"]: p["s"] for p in ask({"refine": size})["parts"]} for size in ("about 2.1 times", "3840 x 2160"))      # 'Refiner' after the sampler
assert list(two) == ["load", "text", "steps", "refine", "decode", "save"] and two["steps"] == a["parts"][2]["s"] and abs(two["refine"] - 39) < 1 and abs(two["decode"] - 32) < 2 and 3.9 < four["refine"] / two["refine"] < 4.1, (two, four)
assert abs(a["total_s"] / 401.7 - 1) < .1, "pod_moose_24_32 took 401.7 s"
k = E.estimate({"clip": {"bits": "1*1+1.65*15", "read_ahead": "off"}, "pc": dict(card="RTX 5090", ram_free_gb=140, ram_gb=80, ssd_gb_s=3.6, lock_gb_s=25)})
assert k["pace"] == "card" and abs(k["total_s"] / 163.9 - 1) < .1, "pod_ksampler_80 took 163.9 s"

assert total(ssd_gb_s=7) < total() < total(ssd_gb_s=2)
assert total(ram_free_gb=60) < total()
assert total({"seconds": 3}) < total() < total({"width": 1280, "height": 720})
assert total({"loras": 1}, ssd_gb_s=12) > total(ssd_gb_s=12)
sound = {"rank": 32, "matrices": 160, "beside": True}                # a LoRA beside the picture: a second sound, of which the clip's tokens see nothing
assert abs(E.lora_seconds([sound], 15990) - .25) < .02 and abs(E.lora_seconds([sound, {"rank": 32, "matrices": 160}], 15990) - .25 - E.lora_seconds(1, 15990)) < .02
assert total({"warm": True, "same_prompt": True}) < total({"warm": True}) < total() < total({"sampler": "heun"})
four = ask({"clips": 4})
assert four["per_clip_s"] < a["per_clip_s"] / 2 and four["plan"]["clips_at_once"] > 1
assert 0 < len(a["faster"]) <= 3 and all(f["per_clip_s"] < a["per_clip_s"] for f in a["faster"])
assert all(set(f["change"].get("clip", {})) <= {"clips"} for f in a["faster"]), "fewer steps or bits are never advice"
assert any("clips" in f["change"].get("clip", {}) for f in a["faster"])
for f in a["faster"]:                                              # the advice is what the estimate says after the click
    b = E.estimate({"clip": f["change"].get("clip", {}), "pc": {**SMALL, **f["change"].get("pc", {})}})
    assert abs(b["total_s"] - f["total_s"]) < 1

for clip, pc in (({"width": 1280, "height": 720, "seconds": 30}, {}), ({"clips": 1, "width": 2048, "height": 2048, "seconds": 5}, {}), ({}, {"ram_free_gb": 12}), ({}, {"card_free_gb": 9})):
    built = dict(E.whole_plan.BUILT)
    E.whole_plan.BUILT.update(dict.fromkeys(built, False))
    b = ask(clip, **pc)
    E.whole_plan.BUILT.update(built)
    assert not b["fits"] and b["why"].endswith("."), b
    if b["largest"]:
        assert ("width" in b["largest"]["clip"]) == ("height" in b["largest"]["clip"])
        assert ask({**clip, **b["largest"]["clip"]}, **pc)["fits"], b

# several prompts with a LoRA or min_bits: as many clips at once as the run's own call of share_out() gives, with a LoRA file of the same size
import inspect
from engine import clips as together, lora as files
plain, size, asked = together.share_out, files.size_gb, []
files.size_gb = lambda specs, experts=False: 0. if experts else E.LORA_GB * len(specs)
together.share_out = lambda *a, **k: asked.append((inspect.signature(plain).bind(*a, **k).arguments, plain(*a, **k))) or asked[-1][1]
changed = 0
for loras, least, disk, steps, bits in ((0, "auto", 3.6, 16, "auto"), (1, "auto", 7, 6, "auto"), (2, "auto", 3.6, 6, "rise"), (0, 2, 7, 6, "auto"), (1, 4, 7, 16, "auto"), (1, 2, 3.6, 6, "2.0"), (1, "auto", 7, 6, "1.65")):
    for clips, ram in ((2, 28), (4, 28), (4, 60)):
        asked.clear()
        ask({"clips": clips, "loras": loras, "min_bits": least, "steps": steps, "bits": bits, "width": 896, "height": 512}, ssd_gb_s=disk, ram_free_gb=ram)
        had, n = asked[0]
        had = {k: v for k, v in had.items() if k not in ("loras", "min_bits", "lora_gb")}
        run = plain(**had, loras=[{"path": "a", "strength": 1., "skip": ()}] * loras, min_bits=None if least == "auto" else least)
        assert n == run, (loras, least, disk, steps, bits, clips, ram, n, run)
        changed += n != plain(**had)
assert changed, "none of these cases depends on the LoRA or min_bits"
together.share_out, files.size_gb = plain, size
assert E.lora_gb(1) == E.lora_gb([{"rank": 32, "matrices": 160}]) == E.LORA_GB and E.lora_gb(0) == E.lora_gb([]) == 0

# cheaper attention: A's times of one layer on the RTX 5090, ms. Two sizes, two numbers per method: the formula must give them back
for setting, short, long in ((dict(method="spark", keep=.1), 36, 1327), (dict(method="spark", keep=.2), 41, 2146), (dict(method="spark adaptive", tau=.9), 43, 2137), (dict(method="spark adaptive", tau=.4), 49.5, 3334),
                             (dict(method="sol", tau=.9), 40.5, 2050), (dict(method="sol", tau=.9, extra_tokens=0), 37, 1847), (dict(method="sol", tau=1.3), 36.5, 1407)):
    one = E._attention({**setting, "full_layers": "", "first_step": 1})
    for tokens, full, ms in ((30714, 70.5, short), (343755, 7396, long)):
        left = full - 1000 * E.attention_saved(one, 0, tokens) / E.LAYERS
        assert abs(left - ms) < max(4, .04 * full), (setting, tokens, left, ms)
long = [E.estimate({"clip": dict(width=720, height=512, seconds=30, steps=8, attention=dict(method=m, first_step=5)), "pc": dict(card="RTX 5090", card_free_gb=31.3, ram_free_gb=100, ssd_gb_s=5.6)})["total_s"] for m in ("mamad 0.7", "mamad", "full")]
assert long[0] == long[1] < long[2], long                                                  # 0.5 computes long clips for 0.7
one = E._attention({"method": "sol", "tau_noise": .4, "first_step": 7})
from engine import sparse
for method in sparse.METHODS[1:]:                                                           # the same automatic values as the attention node, from its inputs and from its object
    auto = dict(method=method, tau=0., tau_noise=-1., keep=0., extra_tokens="auto", first_step=0, last_step=10000, full_layers="auto")
    assert E._attention(auto) == E._attention({"method": method}) == E._attention(sparse.choose(**auto)) and E._attention(auto)["full_layers"] == (0 if method == "mamad 0.7" and sparse.OUTER or method in sparse.other_attention.METHODS else 4)
    assert E._attention({**auto, "keep": .2, "tau": 1.1, "full_layers": "0-9"}) == E._attention(sparse.choose(**{**auto, "keep": .2, "tau": 1.1, "full_layers": "0-9"}))
assert E.attention_saved(one, 5, 60000) == 0 < E.attention_saved(one, 6, 60000, .9) < E.attention_saved(one, 6, 60000)
assert E.attention_saved(E._attention({"method": "spark", "keep": 1.}), 9, 60000) == 0
# Mamad-Attn 0.3.1: T's times of one layer on the RTX 5090, ms: picture tokens, full, RTX 50 kernels, RTX 30 kernels
one = E._attention({"method": "mamad", "first_step": 7})
for picture, full, *times in ((15640, 33, 50, 54), (23800, 53, 64, 69), (30464, 75, 76, 80), (42636, 129, 100, 113), (61200, 246, 146, 165)):
    for card, ms in zip(("NVIDIA GeForce RTX 5090", "RTX 3090"), times):
        assert abs(full - 1000 * E.attention_saved(one, 6, picture + 357, 0., picture, card) / 36 - ms) < 2.6, (picture, card)
assert E.attention_saved(one, 5, 60000, 0., 60000) == 0 == E.attention_saved(one, 6, 5000, 0., 2000)                                         # before its first step, and too few picture tokens
assert E.attention_saved(one, 6, 80000, 0., 60000) == E.attention_saved(one, 6, 60357, 0., 60000)                                           # references save nothing
assert [E.mamad_kernels(n) for n in ("NVIDIA GeForce RTX 5070 Ti", "NVIDIA RTX PRO 4500 Blackwell", "RTX 4090", "NVIDIA RTX 4000 Ada Generation", "NVIDIA GeForce RTX 3060", "NVIDIA A40", "NVIDIA RTX A6000", "Tesla T4", "NVIDIA GeForce RTX 2080 Ti")] == [50, 50, 40, 40, 30, 30, 30, 0, 0]
line = dict(tokens=30814, disk=3.5, rows=[[1.6, 40, 8, 0]] * 4)
assert E._line(json.dumps(line)) and E._line(json.dumps({**line, "attention": None})) and not E._line(json.dumps({**line, "attention": "mamad"}))   # a clip with cheaper attention does not teach the speed of the card
for method, steps, first in (("mamad", 6, 3), ("mamad", 16, 7), ("spark", 16, 7), ("spark", 8, 4), ("sol", 6, 3)):
    assert E.read_clip(dict(width=640, height=368, seconds=5., steps=steps, attention=dict(method=method, first_step=0))).attention["first"] == first

E.whole_plan.BUILT["disk"], disk = True, E.whole_plan.BUILT["disk"]                                # little RAM: layers of the trunk come from the SSD, and that time is only calculated
b = ask(ram_free_gb=12)
assert b["fits"] and b["plan"]["layers_from_ssd"] and not b["exact"] and "only calculated" in b["note"] and b["step"]["read_gb"] > a["step"]["read_gb"] and b["total_s"] > a["total_s"]
for ram, card in ((7, 23.7), (12, 14.6)):                         # so do those of a file with one size, unless trunk_from_ssd is off
    assert ask(ram_free_gb=ram + 4, card_free_gb=card)["plan"]["layers_from_ssd"] and not ask({"weights": "qtip", "disk": False}, ram_free_gb=ram, card_free_gb=card)["fits"]
q = ask({"weights": "qtip"}, ram_free_gb=12, card_free_gb=14.6)
assert q["fits"] and q["plan"]["layers_from_ssd"]
E.whole_plan.BUILT["disk"] = disk

# the plan is the sampler's own
c = E.read_clip({})
share, away = S.choose_card(None, c.tokens + 1000, E.TRUNK, E.INDEX, None, card=(23.7, 25.77))
assert len(away) == a["plan"]["layers_in_ram"] and share == a["plan"]["kept_on_card_gb"]
# as many layers typed as auto keeps: the same ones, not larger ones out of the reserve
for free in range(12, 31):
    try:
        away = S.choose_card(None, 61200, E.TRUNK, E.INDEX, None, card=(free, 99.))[1]
    except S.CardFull:
        continue
    assert S.choose_card(None, 61200, E.TRUNK, E.INDEX, None, layers=S.LAYERS - len(away), card=(free, 99.))[1] == away, free

assert ask({"width": 900})["total_s"] == ask({"width": 896})["total_s"] and ask({"steps": 8, "bits": "1*1+2*15"})["total_s"] == ask({"steps": 8, "bits": "1*1+2*7"})["total_s"] and not S.told()          # as the run, which says it
full = ask({"quality": "full"})                                     # 4 bits in every step, as with the plan; the others as ever
assert full["plan"]["bits"] == [4.] * 16 and full["total_s"] == ask({"bits": "4*16"})["total_s"] > ask({"quality": "best"})["total_s"] and ask({"quality": "best"})["plan"]["bits"] == [1.] + [2.25] * 15 and a["plan"]["bits"] == [1.] + [1.58] * 15
for bad in ({"seconds": -1}, {"steps": "x"}, {"quality": "ultra"}, {"bits": "lots"}, {"sampler": "dpm_adaptive"}):
    try:
        ask(bad)
    except S.SetupError as e:
        assert str(e)
    else:
        raise AssertionError(bad)
for bad in ({"card": "Voodoo 2"}, {"ssd_gb_s": -1}, {"ssd_gb_s": "fast"}):
    try:
        ask(**bad)
    except S.SetupError as e:
        assert str(e)
    else:
        raise AssertionError(bad)
for card in E.cards():
    E.estimate({"pc": {"card": card["name"], "ram_free_gb": 60}})
# the cards that people have: each can be chosen, and a laptop's card is not taken for the one of a PC
names = {c["name"] for c in E.cards()}
for name in ("RTX 5070", "RTX 5060", "RTX 4080", "RTX 4070 Ti SUPER", "RTX 4070", "RTX 4060", "RTX 3090", "RTX 3080", "RTX 3060"):
    assert name in names and E._known(f"NVIDIA GeForce {name}") == name, name
assert E._known("NVIDIA GeForce RTX 4090 Laptop GPU") == "RTX 4090 Laptop" and E._known("NVIDIA GeForce RTX 5080 Laptop GPU") == "RTX 5080 Laptop" and E._known("NVIDIA GeForce RTX 3080 Laptop GPU") is None
speeds = [ask(card=name)["step"]["card_s"] for name in ("RTX 4090", "RTX 4090 Laptop")]
assert speeds[0] < speeds[1], speeds
# clips that a user timed on an RTX 4070 Ti SUPER with 32 GB of RAM and an SSD at 4.8 GB/s, in 8 steps with the QTIP Mix and a LoRA: about 840 s for 30 s at 640 x 352. Without OLD, the estimate says 637
timed = ask({"weights": "qtip15", "width": 640, "height": 352, "seconds": 30., "steps": 8}, card="RTX 4070 Ti SUPER", card_free_gb=15.5, ram_free_gb=26, ssd_gb_s=4.8)
print("30 s on an RTX 4070 Ti SUPER:", round(timed["total_s"]), "s, timed: 840 s")
assert timed["low_s"] < 840 < timed["high_s"] and abs(timed["total_s"] / 840 - 1) < .15, timed["total_s"]
# 8 GB cards made this clip. The estimate says how, instead of "use a PC with more memory"
small = ask({"width": 640, "height": 368, "steps": 8}, card="RTX 4060", card_free_gb=7.6, ram_free_gb=24, ssd_gb_s=3.5)
assert small["fits"] or small["try"] and small["why"].startswith("Close other programs first") and "should run, in about" in small["why"], small["why"]
large = ask({"width": 1920, "height": 1088, "seconds": 60.}, card="RTX 4060", card_free_gb=7.6, ram_free_gb=24)
assert not large["fits"] and large["why"].startswith("Probably does not fit"), large["why"]
# the same settings, once as the page reads them from the workflow and once as the real objects during a run: the same answer
import struct
import tempfile
from types import SimpleNamespace as N

from engine.layout import lengths


class Nested:
    is_nested = True
    def __init__(self, *parts):
        self.parts = parts
    def unbind(self):
        return self.parts


def latent(width, height, seconds, fps=12.5, clips=1):             # as MAGI2HomeEmptyLatent.make
    frames, sound = lengths(seconds + (2 + (fps == 25)) / fps, fps)
    return {"samples": Nested(torch.zeros(1).expand(clips, 48, frames, height // 16, width // 16), torch.zeros(1).expand(clips, 64, sound))}


text = lambda n: [[torch.zeros(1).expand(1, n, 5120), {}]]
folder = tempfile.mkdtemp()
file = os.path.join(folder, "lora.safetensors")
header = json.dumps({f"block.layers.{i}.attention.linear_proj.lora_{x}": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]} for i in range(40) for x, shape in (("A", [16, 6144]), ("B", [6144, 16]))}).encode()
with open(file, "wb") as f:
    f.write(struct.pack("<Q", len(header)) + header)
MODEL = dict(experts="e", trunk="t", ram_gb=None, trunk_layers=None, card_gb=None, ssd_gb_s=None, options=dict(read_ahead="auto", retries=3), unload_models=True)
spark = dict(method="spark", tau=.9, tau_noise=0., keep=.3, extra_tokens=256, first_step=7, last_step=10000, full_layers="0, 1, 38-39")
as_object = N(method="spark", tau=.9, tau_noise=0., keep=.3, extra=256, first=7, last=10000, full_layers=(0, 1, 38, 39))
exact = N(sampler_function=N(__name__="sample_heun"))
mine = {"text_tokens": 300, "width": 896, "height": 512, "seconds": 5., "fps": 12.5, "steps": 16}
levels = [1., .9, .7, .4, 0.]
patcher = N(model=N(settings=dict(model=MODEL, quality="best", bits="auto", audio_shift=3.)), get_model_object=lambda name: N(shift=5.))
CASES = {
    "plain": (mine, {}, (MODEL, text(300), latent(896, 512, 5.)), dict(steps=16)),
    "25 fps, 3 clips": ({**mine, "fps": 25, "clips": 3}, {}, (MODEL, text(300), latent(896, 512, 5., 25, 3)), dict(steps=16)),
    "720p, own bits": ({**mine, "width": 1280, "height": 720, "seconds": 3.3, "bits": "2"}, {}, (MODEL, text(300), latent(1280, 720, 3.3)), dict(steps=16, quality="balanced", bits="2")),
    "Load Model": ({**mine, "trunk_layers": 20, "card_gb": 1., "read_ahead": "off"}, dict(ram_gb=18, ssd_gb_s=5.),
                   ({**MODEL, "trunk_layers": 20, "card_gb": 1., "ram_gb": 18, "ssd_gb_s": 5., "options": dict(read_ahead="off")}, text(300), latent(896, 512, 5.)), dict(steps=16)),
    "LoRA": ({**mine, "loras": [E.lora(file)]}, {}, ({**MODEL, "loras": [dict(path=file, strength=.8), dict(path=file, strength=0.)]}, text(300), latent(896, 512, 5.)), dict(steps=16)),
    "attention": ({**mine, "attention": spark}, {}, ({**MODEL, "attention": as_object}, text(300), latent(896, 512, 5.)), dict(steps=16)),
    "heun, cfg": ({**mine, "sampler": "heun", "cfg": 3.}, {}, (MODEL, text(200), latent(896, 512, 5.), text(400)), dict(steps=16, cfg=3., sampler=exact)),
    "cfg, same prompt twice": ({**mine, "cfg": 3., "same_negative": True}, {}, (MODEL, text(300), latent(896, 512, 5.), text(300)), dict(steps=16, cfg=3.)),
    "denoise": ({**mine, "denoise": .5}, {}, (MODEL, text(300), latent(896, 512, 5.)), dict(steps=16, denoise=.5)),
    "some of the steps": ({**mine, "start_at_step": 4, "end_at_step": 12}, {}, (MODEL, text(300), latent(896, 512, 5.)), dict(steps=16, start_at_step=4, end_at_step=12)),
    "sigmas": ({**mine, "sigmas": levels}, {}, (MODEL, text(300), latent(896, 512, 5.), None, torch.tensor(levels, dtype=torch.float64)), dict(steps=16)),
    "references": ({**mine, "reference_tokens": 1000 + 56 * 40}, {}, (MODEL, text(300), latent(896, 512, 5.)), dict(steps=16, references=dict(ref_audios=[torch.zeros(1000, 64)], ref_images=[torch.zeros(1).expand(48, 1, 56, 40)], ref_videos=[]))),
    "KSampler": ({**mine, "quality": "best", "video_shift": 5., "read_ahead": "off"}, {}, (patcher, text(300), latent(896, 512, 5.)), dict(steps=16)),
}
seen = {}
for name, (clip, pc, objects, settings) in CASES.items():
    real, files = E.request(*objects, **settings)
    assert files == ("e", "t") and real["pc"] == pc, (name, real["pc"])
    page, run = E.estimate({"clip": clip, "pc": {**SMALL, **pc}}), E.estimate({"clip": real["clip"], "pc": {**SMALL, **real["pc"]}})
    assert page == run, (name, {k: (page[k], run[k]) for k in page if page[k] != run[k]})
    json.dumps(run)
    assert run["fits"], (name, run["why"], run["largest"])
    seen[name] = run["total_s"]
fast = lambda name: E.estimate({"clip": CASES[name][0], "pc": {**SMALL, "ssd_gb_s": 50}})
steps = lambda a: next(p["s"] for p in a["parts"] if p["key"] == "steps")
assert steps(fast("LoRA")) > steps(fast("plain")) > steps(fast("attention"))                  # with a quick SSD the card sets the pace, and these change its work
assert steps(fast("references")) > steps(fast("plain")) and seen["cfg, same prompt twice"] == seen["plain"]
assert seen["some of the steps"] < seen["denoise"] and len(fast("heun, cfg")["plan"]["bits"]) == 62 and fast("denoise")["plan"]["bits"][0] == 1.58
assert fast("heun, cfg")["plan"]["bits"][:3] == [1., 1., 1.58] and fast("sigmas")["plan"]["bits"] == [1.58] * 4

# a LoRA for few steps: every expert gets at least 2 bits, the first step too. Bits that the user typed stay, unless min_bits was typed as well
first = lambda clip: ask(clip)["plan"]["bits"][0]
few = ask({"steps": 6, "loras": 1})
assert few["plan"]["bits"] == [2.] * 6 == ask({"steps": 6, "min_bits": 2})["plan"]["bits"]
assert [first({"loras": 1, **x}) for x in ({}, {"steps": 9}, {"steps": 10}, {"steps": 6, "min_bits": 1}, {"steps": 6, "bits": "1.4"}, {"steps": 6, "bits": "1.4", "min_bits": 2}, {"steps": 8, "sampler": "heun"},
                                                 {"steps": 16, "sampler": "heun"})] == [1., 2., 1., 1., 1., 2., 2., 1.]
assert few["step"]["read_gb"] > a["step"]["read_gb"] + 20 and few["total_s"] < a["total_s"]

# a card that nobody measured: a wide range and one sentence, until this PC was measured
b, known = ask(card="RTX 5080", ssd_gb_s=12), ask(ssd_gb_s=12)
assert b["exact"] is False and "not measured" in b["note"] and b["high_s"] > 2 * b["low_s"] and known["exact"] and not known["note"]

# files with the same bits for every expert: nothing to choose, every step reads all that is not kept
for name, gb in (("qtip", 125.93), ("w4a8", 263.64)):
    b = ask({"weights": name})
    p = b["plan"]
    assert b["fits"] and not b["exact"] and "same number of bits" in b["note"] and len(set(p["bits"])) == 1 and abs(b["step"]["read_gb"] - (gb - p["kept_in_ram_gb"] - p["kept_on_card_gb"])) < .3, b
    assert ask({"weights": name, "bits": 1.4, "quality": "best"})["total_s"] == b["total_s"] > a["total_s"] and ask({"weights": name, "clips": 2})["per_clip_s"] < b["per_clip_s"]
big = E.estimate({"clip": {"weights": "qtip", "width": 640, "height": 368}, "pc": dict(card="RTX PRO 6000", card_free_gb=101, ram_free_gb=186, ram_gb=40, ssd_gb_s=8.9)})
assert abs(big["step"]["read_gb"] - 23.4) < 4 and big["pace"] == "card", big                  # C's clip on an RTX PRO 6000
# several generations in one run
def run(*several, clip={}, **pc):
    return E.estimate({"clip": clip, "pc": {**SMALL, **pc}, "generations": list(several)})
one, twin = run({}), run({}, {})
assert abs(one["total_s"] - a["total_s"]) < .2 and one["exact"] and ask({"clips": 2})["total_s"] < twin["total_s"] < 2 * a["total_s"] and twin["high_s"] > 1.3 * twin["per_clip_s"]
different = {"steps": 8}, {"width": 640, "height": 368, "bits": "2"}, {"sampler": "heun", "steps": 4, "seconds": 3}
b = run(*different)
assert [g["steps"] for g in b["generations"]] == [8, 16, 4] and len(b["plan"]["bits"]) == 16 and b["plan"]["bits"][-1] == 2 < b["plan"]["bits"][1]
assert b["plan"]["clips_at_once"] == 2                                                       # the third, 7 passes, takes the place of the first, 8: still 16 rounds
assert b["generations"][0]["done_s"] < b["generations"][2]["done_s"] < b["generations"][1]["done_s"] < b["total_s"] and not b["exact"] and "ifferent generations at once" in b["note"]
assert b["total_s"] < sum(ask(x)["total_s"] for x in different)
large = {"width": 1280, "height": 720, "seconds": 9}
b = run(large, large, large, large)                                                         # not all at once: the next begins when one ends
assert ("Three or more" in b["note"]) == (b["plan"]["clips_at_once"] > 2)
assert b["fits"] and b["plan"]["clips_at_once"] < 4 and len(b["plan"]["bits"]) > 16 and b["generations"][0]["done_s"] < b["generations"][3]["done_s"], b
b = run({**large, "seconds": 30}, {})
assert not b["fits"] and [g["fits"] for g in b["generations"]] == [False, True] and "Generation 1 probably does not fit" in b["why"] and b["try"], b
huge = ask({"width": 16384, "height": 16384})
assert huge["try"] and huge["largest"]["clip"]["width"] < 4096 and "smaller picture" in huge["why"], huge
try:
    ask({"steps": 10000, "clips": 4096})
    raise AssertionError("so many would keep the page waiting")
except S.SetupError as e:
    assert "so many steps and clips" in str(e)
json.dumps(b)
b = E.estimate({"clip": {}, "pc": SMALL, "sweep": [1, 2, 4, 8]})
assert [x["clips"] for x in b["sweep"]] == [1, 2, 4, 8] and b["best_clips"] == 4 and b["sweep"][2]["per_clip_s"] == four["per_clip_s"], (b["sweep"], b["best_clips"])
assert total({"texts": 3}) > total() + 10 and E.cores() > 0

# learning: a PC whose card is 20% slower than calculated, then one whose SSD is
E._this_card, S.check_card = lambda: ("NVIDIA GeForce RTX 5090", 170, 32.5, 33.67), lambda device: None
with tempfile.TemporaryDirectory() as where:
    def line(seconds, gb, disk, waited, card="NVIDIA GeForce RTX 5090"):
        r = dict(card=card, tokens=30814, disk=disk, stay=75., card_gb=3., rows=[[1., 58., 17., 9.]] + [[1.58, gb, seconds, waited]] * 15)
        with open(os.path.join(where, "runs.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\nnot json\n")
    mine = lambda **pc: E.estimate({"pc": dict(ram_free_gb=100, **pc)}, where=where)
    before = mine()
    assert before["learned"]["runs"] == 0
    line(8.4, 20., 10., .1)
    after = mine()
    assert after["learned"]["runs"] == 1 and after["pc"]["card_speed"]["from"] == "learned" and abs(after["learned"]["last_measured_s"] - 143) < .1
    assert abs(after["step"]["card_s"] / before["step"]["card_s"] - 1.2) < .01, (after["step"], before["step"])
    for i in range(5):
        line(14.4, 48., 5., 6.)
    b = mine()                                                    # the SSD's speed is the last clip's, and reading took 1.5 times as long as that says
    assert b["pc"]["ssd_gb_s"] == {"value": 5., "from": "learned"} and abs(b["step"]["read_s"] / (b["step"]["read_gb"] / 5 * 1.5) - 1) < .01
    assert mine(ssd_gb_s=3.5)["step"]["read_s"] == before["step"]["read_s"]                   # typed: this SSD's past says nothing about it
    # a card whose speed was only calculated, and wrong: after one clip the estimate follows the clip, whatever set its pace
    E._this_card = lambda: ("NVIDIA GeForce RTX 4090", 128, 24., 25.25)
    guess = mine()
    line(19., 60., 7., .2, "NVIDIA GeForce RTX 4090")
    b = mine()
    # its range gets narrower from "calculated" to "measured" to "one finished clip"
    width = lambda e: (e["high_s"] - e["low_s"]) / e["per_clip_s"]
    with tempfile.TemporaryDirectory() as other:
        with open(os.path.join(other, "pc.json"), "w") as f:
            json.dump(dict(card_speed=7. / 15.6, ssd_gb_s=7., pcie_gb_s=25.), f)
        m = E.estimate({"pc": dict(ram_free_gb=100)}, where=other)
    # the kernels' sum is 15.6 s here; real steps were 0.99 to 1.49 times that
    assert m["low_s"] < m["per_clip_s"] - (1.02 - .98) * 15.6 * 15 and m["high_s"] > m["per_clip_s"] + (1.49 - 1.02) * 15.6 * 15, m
    assert not m["exact"] and "first clip" in m["note"] and m["pc"]["card_speed"]["from"] == "measured" and width(guess) > width(m) > width(b), (width(guess), width(m), width(b))
    assert not guess["exact"] and b["exact"] and abs(b["step"]["card_s"] - 19) < .1 and guess["low_s"] < b["per_clip_s"] < guess["high_s"], (b["step"], guess)
# the text encoder and decoding are learned too. Lines of a kind that is not known are skipped, and older lines without these values still count
with tempfile.TemporaryDirectory() as where:
    E._this_card = lambda: ("NVIDIA GeForce RTX 5090", 170, 32.5, 33.67)
    parts = lambda **clip: (lambda e: ({p["key"]: p["s"] for p in e["parts"]}, e))(E.estimate({"clip": clip, "pc": dict(ram_free_gb=100)}, where=where))
    clip = dict(card="NVIDIA GeForce RTX 5090", tokens=30814, disk=3.6, stay=75., card_gb=3., ring=3.5, side=2., rows=[[1., 58., 17., 9.]] + [[1.58, 20., 7., .1]] * 15)
    def add(**line):
        with open(os.path.join(where, "runs.jsonl"), "a") as f:
            f.write(json.dumps({"version": 1, **line}) + "\n")
    add(**clip)
    old, e = parts(read_ahead="off")
    add(part="decode", card="NVIDIA GeForce RTX 5090", width=896, height=512, frames=65, decode_seconds=2 * old["decode"])
    add(part="something new", card="NVIDIA GeForce RTX 5090")
    add(**clip, text_seconds=None, read_ahead=[False, "the text was there already"], torch_threads=[6, False], reader="c")
    new, f = parts(read_ahead="off")
    assert f["learned"]["runs"] == 2 and abs(new["decode"] / old["decode"] - 2) < .05 and new["text"] == old["text"] and new["steps"] == old["steps"], (old, new)
    add(**clip, text_seconds=1.5 * old["text"], read_ahead=[False, "the text was there already"], torch_threads=[6, False], reader="c")
    new, g = parts(read_ahead="off")
    assert abs(new["text"] / old["text"] - 1.5) < .02 and g["high_s"] - g["low_s"] < e["high_s"] - e["low_s"], (old, new)
    assert parts(read_ahead="off", same_prompt=True)[0]["text"] == 0
with tempfile.TemporaryDirectory() as where:                      # beside the reading ahead: a clip that took as long as estimated teaches nothing
    for warm in (False, True):
        small = lambda: parts(warm=warm, read_ahead="on")[0]["text"]
        guess = small()
        add(**{**clip, "stay": E.estimate({"clip": dict(read_ahead="on"), "pc": dict(ram_free_gb=100)}, where=where)["plan"]["kept_in_ram_gb"]}, text_seconds=guess, read_ahead=[True, ""])
        assert abs(small() / guess - 1) < .06, (small(), guess)
times = []
for i in range(20):
    t = time.perf_counter()
    ask({"clips": 4})
    times.append(time.perf_counter() - t)
print(f"good. One estimate takes {sorted(times)[10] * 1e3:.0f} ms")
