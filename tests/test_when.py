"""LoRAs that leave out steps: the noise levels, which LoRAs work in which step, the bits, and what the report says. Runs without a card and without the model."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
get = lambda name: __import__(f"{Path(__file__).resolve().parents[1].name}.engine.{name}", fromlist=["x"])
steps, layout, lora, model, report, estimate, settings, when = map(get, ("steps", "layout", "lora", "model", "report", "estimate", "settings", "when"))
near = lambda a, b: len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) < 1e-12
def spec(first=None, last=None, strength=1., name="a"):
    return dict(path=f"/x/{name}.safetensors", strength=strength, skip=(), **({} if first is None else {"first": first}), **({} if last is None else {"last": last}))

# 4 short steps and 6 others: the first quarter of 16 steps, then the last three quarters of 8
for shift, sound in ((7., 3.), (3.5, 3.)):
    short, long, both = steps.schedule(16, shift, sound), steps.schedule(8, shift, sound), steps.schedule(10, shift, sound, short=4)
    for i in range(2):
        assert near(both[i], (*short[i][:4], *long[i][2:])), i
for n, short in ((8, 0), (8, 8), (8, 9), (16, 4), (20, 4), (1, 0)):   # nothing to shorten: the same bits as before
    assert layout.pace(n, short) == [1 - i / n for i in range(n + 1)] and steps.schedule(n, short=short) == steps.schedule(n)
for n in range(2, 16):
    for short in range(1, n):
        even = layout.pace(n, short)
        assert len(even) == n + 1 and even[0] == 1 and even[-1] == 0 and all(a > b for a, b in zip(even, even[1:]))

# how many steps are short
count = when.short_steps
assert [count(x) for x in ((), None, [spec()], [spec(5)], [spec(5, 4)], [spec(None, 4)], [spec(5, None, 0)])] == [0, 0, 0, 4, 0, 0, 0]
def named(name):
    return lambda first=None, last=None, strength=1., **more: dict(spec(first, last, strength, name), **more)
style, other, v3, ludicrous = map(named, ("style", "other", "magi2_dmd2_v3_4-6step_WIP_g0042", "magi2_ludicrous_preview_lora_bf16"))
assert count([v3(5)]) == count([v3(5), style()]) == count([spec(5), spec(3)]) == 4                 # a style from step 1 does not help with long steps
assert count([ludicrous(1, 6), other(6)]) == count([other(6), ludicrous()]) == count([ludicrous(None, 3), ludicrous(3)]) == 0         # a LoRA for few steps is there already
assert count([ludicrous(None, 3), v3(3, 6), other(5)]) == count([style(None, 3), style(3)]) == count([v3(), v3(5)]) == 0             # several in turn, or the same file
assert count([ludicrous(None, 3), other(6)]) == count([ludicrous(2), other(6)]) == count([ludicrous(None, None, 0.), other(6)]) == count([ludicrous(kinds=(0., 1.)), other(6)]) == 5
early, late_ = v3(noise=(1., .9), set="a."), v3(noise=(.9, 0.), set="b.")                          # a file with a set for each part of the clip: together they are everywhere
assert count([early, late_, other(6)]) == 0 and count([early, other(6)]) == count([late_, other(6)]) == 5
assert count([spec(None, 4, .4), spec(5, None, .8)]) == 0                          # one hands over to the other
assert when.length_note(10, 4).startswith("Steps 1 to 4 are as long as in a clip of 16 steps") and when.length_note(8, 1).startswith("Step 1 is")
assert when.length_note(16, 4) is when.length_note(8, 0) is when.length_note(4, 4) is None

# the automatic start of Attention stays at the same point of the clip
assert [layout.first_step("mamad", n) for n in (6, 8, 16)] == [3, 4, 7] == [layout.first_step("mamad", n, True, 0) for n in (6, 8, 16)]
assert layout.first_step("mamad", 10, True, 4) == 6 and layout.first_step("mamad", 16, True, 4) == 7 and layout.first_step("mamad", 8, True, 8) == 4

# which LoRAs work together, and from which step on
assert when.sets([]) == [(1, ())] and when.sets([spec(), spec(None, None, 0)]) == [(1, (0,))]
assert when.sets([spec(5)]) == [(1, ()), (5, (0,))] and when.sets([spec(None, 4)]) == [(1, (0,)), (5, ())]
assert when.sets([spec(3, 6), spec(), spec(5)]) == [(1, (1,)), (3, (0, 1)), (5, (0, 1, 2)), (7, (1, 2))]
assert when.sets([spec(None, 4, .4), spec(5, None, .8)]) == [(1, (0,)), (5, (1,))]
loaded = []
real, lora.load = lora.load, lambda specs, trunk, device, log=None: loaded.append(len(specs)) or ({7: {"p": [s["path"][3] for s in specs]}} if specs else {})
try:
    assert lora.stages([spec()], None, "cpu") == [(1, {7: {"p": ["a"]}})] and lora.stages([], None, "cpu") == [(1, {})]
    late, first = lora.stages([spec(5)], None, "cpu"), lora.stages([spec(None, 4)], None, "cpu")
    loaded.clear()
    again = lora.stages([spec(3, 4)], None, "cpu")
finally:
    lora.load = real
assert late == [(1, {}), (5, {7: {"p": ["a"]}})] and [bool(x) for _, x in first] == [True, False]
assert [s for s, _ in again] == [1, 3, 5] and again[0][1] is again[2][1] and len(loaded) == 2          # each set is loaded once

def works(stages, levels, asked=None):
    clip, out = SimpleNamespace(stages=when.timed(stages, levels), loras=None), []
    for level in asked or levels[:-1]:
        model.turn(clip, level)
        out.append(int(bool(clip.loras)))
    return out
levels = steps.schedule(10, short=4)[0]
assert when.timed([(1, {})], levels) is None
assert works(late, levels) == [0] * 4 + [1] * 6 and works(first, levels) == [1] * 4 + [0] * 6 and works(again, levels) == [0, 0, 1, 1] + [0] * 6
assert works(late, steps.schedule(10, 3.5, short=4)[0]) == [0] * 4 + [1] * 6                       # Small Steps have levels of their own
assert works(late, [float(torch.tensor(v, dtype=torch.float32)) for v in levels]) == [0] * 4 + [1] * 6
assert works(late, [v for v in levels[:-1] for _ in range(2)] + [0.]) == [0] * 8 + [1] * 12         # cfg: two passes per step
assert works(late, steps.schedule(4)[0]) == [0] * 4
clip = SimpleNamespace(stages=when.timed(late, levels), loras=None)
model.turn(clip, torch.tensor([0., levels[3], levels[3]])); assert clip.loras == {}                 # given pictures are at time 0
model.turn(clip, torch.tensor([0., levels[4], levels[4]])); assert clip.loras
plain = SimpleNamespace(loras="own")
model.turn(plain, .5); assert plain.loras == "own"

# a sampler that begins later, and one that also asks between two steps
assert when.behind([spec()], 4) == [spec()] and [when.span(s) for s in when.behind([spec(5), spec(None, 4), spec(3, 8)], 4)] == [(1, when.END), (1, 0), (1, 4)]
assert works([(1, {}), (5, {1: 1})], levels) == [0] * 4 + [1] * 6
between = [v for a, b in zip(levels, levels[1:]) for v in (a, (a + b) / 2)]
passes = when.for_passes([spec(5), spec(None, 4), spec(3, 8), spec(11), spec()], levels, between)
assert [when.span(s) for s in passes] == [(9, when.END), (1, 8), (5, 16), (21, when.END), (1, when.END)] and when.for_passes([spec()], levels, between) == [spec()]
assert when.for_passes([spec(5)], levels, [v for v in levels[:-1] for _ in range(2)])[0]["first"] == 5

# bits: the steps without the LoRA are as in a clip of 16 steps
least = lambda loras, levels, **k: settings.least_bits(None, levels, loras, **k)
assert least([spec(5)], levels) == [1] * 4 + [2] * 6 and least([spec()], steps.schedule(8)[0]) == [2] * 8 and least([spec()], steps.schedule(16)[0]) == [1] * 16
assert least([spec(5)], levels, typed=True) == [1] * 10 and least([], steps.schedule(6)[0]) == [1] * 6 and settings.least_bits(2, levels, []) == [2] * 10

# the report
say = lambda some, levels: [(isinstance(x, report.Changed), str(x)) for x in when.lines(some, levels)]
assert say([spec(5), style(), spec(3, None, 0), other(1, 10)], levels) == [(False, "a.safetensors: steps 5 to 10 of 10.")] and say([spec(10)], levels) == [(False, "a.safetensors: only step 10 of 10.")]
assert say([spec(9)], steps.schedule(8)[0]) == [(True, "a.safetensors: not used, because it starts at step 9, and this sampler makes 8.")]
assert say([spec(5, 4)], levels) == [(True, "a.safetensors: not used, because last_step 4 comes before first_step 5.")]
assert say(when.behind([spec(None, 4)], 4), steps.schedule(6)[0]) == [(True, "a.safetensors: not used, because it ends before this sampler starts.")]
assert say(passes[:1], [*between, 0.]) == [(False, "a.safetensors: steps 5 to 10 of 10.")]
assert say([spec(1, 3), spec(3), style()], levels) == [(False, x) for x in ("a.safetensors: steps 1 to 3 of 10.", "a.safetensors: steps 3 to 10 of 10.", "a.safetensors: works twice in step 3, so its strengths add up there.")]
assert say([spec(), spec(5)], levels)[-1] == (False, "a.safetensors: works twice in steps 5 to 10, so its strengths add up there.") and len(say([spec(1, 4), spec(5)], levels)) == 2
picture, sound = spec(None, None, .5), dict(spec(), kinds=(0., 1.), beside=True)                   # beside the picture, but not only
assert say([sound, dict(picture, kinds=(.5, 0.))], levels) == [(False, "a.safetensors: " + x) for x in ("strength 1 for the sound, beside the picture.", "strength 0.5 for the picture, 0 for the sound.",
    "strength_model 0.5 changes the picture too. For the sound alone, set it to 0.")]
assert say([sound, style()], levels) == [(False, "a.safetensors: strength 1 for the sound, beside the picture, which stays as it is without it.")]

# the estimate knows the short steps
assert near(estimate.noise_levels(10, short=4), levels) and near(estimate.noise_levels(8), steps.schedule(8)[0])
print("LoRAs that leave out steps: levels, sets, pictures, passes, small sizes, bits, report and estimate are right")
