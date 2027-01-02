"""LoRAs for a part of the clip, and files with several sets of weights: which set works in which step, whatever the steps, the sampler, the size and the rounding. Without a card."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
get = lambda name: __import__(f"{ROOT.name}.engine.{name}", fromlist=["x"])
E, improve, L, lora_sets, M, resume, session, S, when, steps, Y = map(get, ("estimate", "improve", "lora", "lora_sets", "model", "resume", "session", "settings", "when", "steps", "second_sound"))
schedule = steps.schedule

torch.manual_seed(1)
cpu, where = torch.device("cpu"), tempfile.mkdtemp()
file = lambda name: os.path.join(where, name)
one, two = "block.layers.7.mlp.shared_down_proj", "block.layers.9.attention.linear_proj"


class Trunk:
    at = {one + ".weight": ("I8", [6144, 2048], 0, 0), two + ".weight": ("I8", [6144, 6144], 0, 0)}


def write(name, rank, layers=(one, two), meta=None, alpha=None):
    out = {}
    for layer in layers:
        out[layer + ".lora_A"], out[layer + ".lora_B"] = torch.randn(rank, Trunk.at[layer + ".weight"][1][1]).bfloat16(), torch.randn(6144, rank).bfloat16()
        if alpha:
            out[layer + ".alpha"] = torch.tensor(alpha)
    save_file(out, file(name), metadata=meta)
    return file(name)


def same(a, b):
    """The same matrices, bit for bit."""
    return a.keys() == b.keys() and all(a[i].keys() == b[i].keys() and all(torch.equal(x, y) for p in a[i] for r, s in zip(a[i][p].parts, b[i][p].parts) for x, y in zip(r, s)) for i in a)


parts = [write("a.safetensors", 8, meta={"lora_alpha": "4", "steps": "4", "method": "ours"}), write("b.safetensors", 4, (two,), alpha=2.), write("c.safetensors", 16, (one,))]
three = file("three.safetensors")
said = subprocess.run([sys.executable, str(ROOT / "engine" / "lora_sets.py"), three, parts[0], "1-0.977", parts[1], "0.977-0.79", parts[2], "0.79-0"], capture_output=True, text=True)
assert said.returncode == 0 and "set 2: noise levels 0.977 to 0.79" in said.stdout, said
meta, head, _ = lora_sets.header(three)
assert meta["steps"] == "4" and "lora_alpha" not in meta and json.loads(meta["lora_sets"])[0]["alpha"] == 4. and len(head) == 4 + 3 + 2
joined = load_file(three)
for i, path in enumerate(parts, 1):                                  # every tensor as it was
    for key, x in load_file(path).items():
        assert torch.equal(joined.pop(f"set{i}.{key}"), x)
assert not joined and not os.path.exists(three + ".part")
for wrong in ([parts[0], parts[0], "1-0"], [file("x"), three, "1-0"], [file("x"), parts[0], "0.5-1"], [file("x"), parts[0], "1"], [file("x"), file("none"), "1-0"], [file("x"), parts[0]]):
    said = subprocess.run([sys.executable, str(ROOT / "engine" / "lora_sets.py"), *wrong], capture_output=True, text=True)
    assert said.returncode and "Traceback" not in said.stderr and not os.path.exists(file("x")), said

# one file, three sets: as three files, bit for bit
L.check(three)
specs = L.specs_of(three, .8, "1", "9:0.5")
assert [s["set"] for s in specs] == ["set1.", "set2.", "set3."] and all(s["kinds"] == (.8, 1.) and s["shares"] == ((9, .5),) for s in specs)
for spec, path in zip(specs, parts):
    S.told()
    assert same(L.load([spec], Trunk, cpu), L.load([L.spec_of(path, .8, "1", "9:0.5")], Trunk, cpu)) and not S.told()


def active(specs, levels, calls=None):
    """For every pass, the numbers of the LoRAs that work in it: placed as the session does, then chosen by the model from the noise level alone."""
    levels = levels if calls is None else (*calls, 0.)
    specs, out = when.placed(specs, levels), []
    clip = SimpleNamespace(stages=when.timed(when.sets(specs), levels), loras=when.sets(specs)[0][1])
    for level in levels[:-1]:
        M.turn(clip, level)
        out.append(clip.loras)
    assert [bool(x) for x in out] == when.working(specs, levels)
    return out


sets = lambda n, **k: [x[0] for x in active(specs, schedule(n, **k)[0])]
assert sets(4) == [0, 1, 1, 2] and sets(8) == [0, 0, 1, 1, 1, 1, 2, 2] and sets(2) == [0, 1] and sets(1) == [0]
assert sets(16) == [0] * 3 + [1] * 8 + [2] * 5, sets(16)
for n in range(1, 60):                                               # at every number of steps and shift exactly one set, by the level at which the step begins
    for shift in (7., 3.5, 12.):
        levels = schedule(n, shift)[0]
        assert sets(n, shift=shift) == [0 if v > .978 else 1 if v > .791 else 2 for v in levels[:-1]], (n, shift)

# a border right at a step: rounding doesn't matter
exact = file("exact.safetensors")
lora_sets.join(exact, [(parts[0], 1., .7), (parts[2], .7, 0.)])
levels = schedule(4)[0]
for off in (0, 1e-7, -1e-7, 5e-4, -5e-4):
    assert active(L.specs_of(exact, 1.), [v + off if 0 < v < 1 else v for v in levels]) == [(0,)] * 3 + [(1,)], off
assert active(L.specs_of(exact, 1.), [float(torch.tensor(v)) for v in levels]) == [(0,)] * 3 + [(1,)]

# start_percent and end_percent
assert L.specs_of(parts[0], .8) == [L.spec_of(parts[0], .8)] == [dict(path=parts[0], strength=.8, skip=())]          # nothing set: as before
for n in (4, 8, 12, 16):
    early, late = L.specs_of(parts[0], 1., end=.75), L.specs_of(parts[1], 1., start=.75)
    assert active(early + late, schedule(n)[0]) == [(0,)] * (3 * n // 4) + [(1,)] * (n // 4), n
    assert active(early + late, schedule(n)[0]) == active([dict(early[0], noise=(1, 0), last=3 * n // 4), dict(late[0], noise=(1, 0), first=3 * n // 4 + 1)], schedule(n)[0])
assert [s["set"] for s in L.specs_of(three, 1., end=.1)] == ["set1."] and [s["set"] for s in L.specs_of(three, 1., start=.2)] == ["set2.", "set3."]
assert active(L.specs_of(three, 1., first=3, last=7), schedule(8)[0]) == [()] * 2 + [(1,)] * 4 + [(2,), ()]
style = [L.spec_of(parts[2], .3)]                                    # another LoRA beside them, in all steps
assert active(specs + style, levels) == [(0, 3), (1, 3), (1, 3), (2, 3)]
assert when.short_steps(specs) == when.short_steps(early + late) == 0          # the steps keep their length
assert when.short_steps(L.specs_of(three, 1., first=5)) == 4

# samplers that ask between two steps, cfg, a later start, Improve Clip, Small Steps
between = [v for a, b in zip(levels, levels[1:]) for v in ((a, (a + b) / 2) if b else (a,))]
passes = when.for_passes(specs, levels, between)
assert active(passes, None, between) == [(0,)] * 2 + [(1,)] * 4 + [(2,)] and not any("noise" in s for s in passes)
assert active(specs, None, [v for v in levels[:-1] for _ in "12"]) == [(0,)] * 2 + [(1,)] * 4 + [(2,)] * 2
assert active(when.behind(specs, 2), levels[2:]) == [(1,), (2,)]
whole = schedule(8)[0]
assert improve.loras(specs, 8, 0, [.5, .375, .25, .125, 0.]) == specs and active(specs, whole[4:]) == [(1,), (1,), (2,), (2,)]
small = schedule(8, 3.5)[0]                                          # small steps have levels of their own; the set changes at the same step
clip, seen = SimpleNamespace(stages=when.timed(when.sets(when.placed(specs, whole)), small), loras=None), []
for level in small[:-1]:
    M.turn(clip, level)
    seen.append(clip.loras[0])
assert seen == sets(8)

# the report
say = lambda some, levels: [str(x) for x in when.lines(when.placed(some, levels), levels)]
plain = L.specs_of(three, 1.)
assert say(plain, levels) == [f"three.safetensors (set {i}): {t} of 4." for i, t in ((1, "only step 1"), (2, "steps 2 to 3"), (3, "only step 4"))], say(plain, levels)
assert say(plain, schedule(2)[0])[2] == "three.safetensors (set 3): not used, because none of the 2 steps begins between its noise levels 0.79 and 0."
assert [str(x) for x in when.lines(when.for_passes(plain, levels, between), (*between, 0.))] == say(plain, levels)
Changed = get("report").Changed                                      # sets with the same strengths are one LoRA, and a set that no step reaches is no warning as long as another one works
steps_of = [f"three.safetensors (set {i}): {t} of 4." for i, t in ((1, "only step 1"), (2, "steps 2 to 3"), (3, "only step 4"))]
assert say(specs, levels) == ["three.safetensors: strength 0.8 for the picture, 1 for the sound; layers 9 at 0.5 times the strength.", *steps_of] and L.said(specs) == [(.8, 1.)] and L.said(plain) == [1.], say(specs, levels)
other = [dict(specs[0], kinds=(.4, 1.)), *specs[1:]]
assert say(other, levels)[:2] == ["three.safetensors (set 1): strength 0.4 for the picture, 1 for the sound; layers 9 at 0.5 times the strength.", steps_of[0]] and len(say(other, levels)) == 6 and len(L.said(other)) == 3
both = [*(dict(s, beside=True, kinds=(0., 1.)) for s in plain), *(dict(s, kinds=(.8, 0.)) for s in plain)]              # 'beside the picture' with a strength for the picture too
assert L.said(both) == [(0., 1.), (.8, 0.)] and len([x for x in say(both, levels) if ": strength " in x]) == 2 and say(both, levels)[-1].endswith(": strength_model 0.8 changes the picture too. For the sound alone, set it to 0.") and L.said([*style, *plain, dict(plain[0], strength=0.)]) == [.3, 1.]
warned = lambda some, levels: [str(x) for x in when.lines(when.placed(some, levels), levels) if isinstance(x, Changed)]
assert not warned(plain, schedule(2)[0]) and not warned(plain, schedule(8)[0][5:]) and len(warned(plain[:1], schedule(8)[0][5:])) == 1, warned(plain, schedule(8)[0][5:])

# memory, bits, time
trunk = lambda path: L.size_gb([L.spec_of(path, 1.)])
assert abs(L.size_gb(when.placed(plain, levels)) - sum(map(trunk, parts))) < 1e-9 and L.size_gb(L.specs_of(three, 0.)) == 0          # all sets lie on the card, each once
assert [E.lora(three, 1., (), L.mine(s))["rank"] for s in plain] == [8, 4, 16] and E.lora(three, 1., (9,), L.mine(plain[0]))["matrices"] == 1
assert S.least_bits(None, levels, when.placed(plain, levels)) == S.least_bits(None, levels, [L.spec_of(parts[0], 1.)]) == [2] * 4
request, _ = E.request(dict(experts="x", trunk="y", loras=plain), steps=4)
c = E.read_clip(request["clip"])
assert c.active == [(0,), (1,), (1,), (2,)] and c.least == [2] * 4 and not c.short, (c.active, c.least)

# the clip's name: another range or set is another clip, and what was there before keeps its name
old = lambda l: (str(l["path"]), float(l["strength"]), tuple(l.get("skip", ())), *when.span(l), l.get("kinds"), l.get("shares"))
assert session._named([L.spec_of(parts[0], .8, first=5)]) == (old(L.spec_of(parts[0], .8, first=5)),)
different = [plain, plain[:1], plain[1:], L.specs_of(three, 1., end=.9), L.specs_of(exact, 1.), L.specs_of(parts[0], 1.), L.specs_of(parts[0], 1., start=.5), L.specs_of(parts[0], 1., end=.5)]
assert len({session._named(x) for x in different}) == len(different)
assert len({resume.key(parts[0], parts[1], when.placed(x, levels), None) for x in different}) == len(different)

# files of others: a first set without a prefix, a strength of its own, damaged lists, and a set in which nothing fits
a, b = load_file(parts[0]), load_file(parts[2])
meta = lambda *x: {"lora_sets": json.dumps(list(x))}
bare = file("bare.safetensors")
save_file({**a, **{"late." + k: v for k, v in b.items()}}, bare, metadata=meta({"prefix": "", "from": 1, "to": .5}, {"prefix": "late.", "from": .5, "to": 0, "strength": .5, "name": "end"}))
found = L.specs_of(bare, .8)
assert [L.label(s) for s in found] == ["bare.safetensors (set 1)", "bare.safetensors (end)"] and [s["strength"] for s in found] == [.8, .4]
assert same(L.load(found[1:], Trunk, cpu), L.load([L.spec_of(parts[2], .4)], Trunk, cpu)) and sorted(L.load(found[:1], Trunk, cpu)) == [7, 9]
few = file("few.safetensors")                                        # a set made for few, long steps: it stays out where more than 4 begin between its levels
save_file({**{"early." + k: v for k, v in a.items()}, **b}, few, metadata=meta({"prefix": "early.", "from": 1, "to": .906, "name": "first steps", "most_steps": 4}, {"prefix": "", "from": .906, "to": 0, "name": "later steps"}))
found = L.specs_of(few, 1.)
for n, there in ((6, 3), (8, 4), (10, 5), (11, 5), (12, 6), (16, 7), (20, 9)):
    assert active(found, schedule(n)[0]) == [(0,) if there <= 4 else ()] * there + [(1,)] * (n - there), n
long, paced = schedule(16)[0], schedule(11, short=8)[0]              # two samplers with half of the 16 steps each; 11 steps, of which the first 8 are as long as in a clip of 16
assert active(found, long[:9]) == [()] * 7 + [(1,)] and active(when.behind(found, 8), long[8:]) == [(1,)] * 8 and active(found, paced) == [()] * 7 + [(1,)] * 4
cut = L.specs_of(few, 1., start=.2)                                  # the user cuts the set: what counts is still how long its steps are
assert active(cut, schedule(8)[0]) == [()] * 2 + [(0,)] * 2 + [(1,)] * 4 and active(cut, long) == [()] * 7 + [(1,)] * 9
assert say(found, long) == ["few.safetensors (first steps): not used, because it is made for fewer and longer steps.", "few.safetensors (later steps): steps 8 to 16 of 16."], say(found, long)
assert not warned(found, long) and len(warned(found[:1], long)) == 1 and say(found, schedule(8)[0]) == ["few.safetensors (first steps): steps 1 to 4 of 8.", "few.safetensors (later steps): steps 5 to 8 of 8."]
assert session._named(when.placed(found, long)) != session._named(when.placed(found, schedule(8)[0])) and L.size_gb([s for s in when.placed(found, long) if when._used([s])]) < L.size_gb(found)
for n, there in ((8, [(0,)] * 4), (16, [()] * 7)):                   # the estimate counts what the run uses
    assert E.read_clip(E.request(dict(experts="x", trunk="y", loras=found), steps=n)[0]["clip"]).active == there + [(1,)] * (n - len(there)), n

# a set that works on MAGI-2's own sound beside the picture: with a strength of its own and in any number of steps. Anywhere else the file is as it was
own = file("own.safetensors")
save_file(load_file(few), own, metadata=meta({"prefix": "early.", "from": 1, "to": .906, "strength": .5, "alpha": 4, "name": "first steps", "most_steps": 4, "on_own_sound": 2}, {"prefix": "", "from": .906, "to": 0, "name": "later steps"}))
found = L.specs_of(own, 0., "1")
aside = [dict(s, beside=True) for s in found]
for n, there in ((6, 3), (8, 4), (12, 6), (16, 7), (20, 9)):
    levels, late = schedule(n)[0], [(1,)] * (n - there)
    assert active(found, levels) == [(0,) if there <= 4 else ()] * there + late and active(aside, levels) == [(0,)] * there + late, n
    led, usual = when.for_passes(aside, levels, levels[:-1]), when.for_passes(found, levels, levels[:-1])                        # a sampler that leads cannot make a second sound
    assert active(Y.with_picture(led), None, levels[:-1]) == active(usual, None, levels[:-1]) == active(found, levels) and Y.with_picture(led) == Y.with_picture(usual), n
    for specs, sampler, cfg, want in ((aside, "euler", 1, (0,)), (aside, "uni_pc", 1, (0,)), (found, "euler", 1, None), (aside, "lcm", 1, None), (aside, "euler", 2, None)):      # the estimate counts what the run uses
        c = E.read_clip(E.request(dict(experts="x", trunk="y", loras=specs), sampler=sampler, steps=n, cfg=cfg, same_negative=True)[0]["clip"])
        assert c.active == [want or ((0,) if there <= 4 else ())] * there + late, (n, sampler, cfg, c.active)
when_ = lambda some, levels: [x for x in say(some, levels) if "strength" not in x]
assert when_(aside, long) == ["own.safetensors (first steps): steps 1 to 7 of 16, on MAGI-2's own sound.", "own.safetensors (later steps): steps 8 to 16 of 16."], say(aside, long)
assert when_(found, long) == ["own.safetensors (first steps): not used, because it is made for fewer and longer steps.", "own.safetensors (later steps): steps 8 to 16 of 16."], say(found, long)
every = [dict(s, noise=(1., 0.)) for s in aside[:1]]                 # in all steps: the line stays, because it says more than the steps
assert when_(every, schedule(8)[0]) == ["own.safetensors (first steps): steps 1 to 8 of 8, on MAGI-2's own sound."] and not when_([dict(s, noise=(1., 0.)) for s in found[1:]], schedule(8)[0])
sound = lambda found: {i: {name: L.Lora([x.part(1)]) for name, x in some.items()} for i, some in found.items()}
there = lambda some: [(step, x.on_own) for step, x in Y.load(when.placed(some, long), Trunk, cpu, lambda line: None)]
now = Y.load(when.placed(aside, long), Trunk, cpu, lambda line: None)
assert [(step, x.on_own) for step, x in now] == [(1, True), (8, False)] and same(now[0][1], sound(L.load([L.spec_of(parts[0], 0., "2")], Trunk, cpu))) and same(now[1][1], sound(L.load([L.spec_of(parts[2], 0., "1")], Trunk, cpu)))
assert there(aside[1:]) == [(1, False), (8, False)] and there([dict(s, beside=True) for s in L.specs_of(few, 0., "1")]) == [(1, False), (8, False)] and Y.load(found, Trunk, cpu, None) is None
style = dict(L.spec_of(parts[1], 0., "0.3"), beside=True)            # another LoRA beside the picture: one that asks for the own sound is enough, and each keeps its strength
assert there([style, *aside]) == there([*aside, style]) == [(1, True), (8, False)] and there([dict(style, last=3), *aside[:1]]) == [(1, True), (4, True), (8, False)]
mixed = sound(L.load([L.spec_of(parts[0], 0., "2"), L.spec_of(parts[1], 0., "0.3")], Trunk, cpu))
assert same(Y.load(when.placed([*aside, style], long), Trunk, cpu, lambda line: None)[0][1], mixed)
state = "video", "the own sound", "the second sound"
for some, want in ((now[0][1], state[1]), (now[1][1], state[2]), ({}, state[2])):
    assert Y.Second(SimpleNamespace(A=3), some).begins(state) == want
different = found, aside, [{k: v for k, v in s.items() if k != "on_own"} for s in aside]
assert len({session._named(x) for x in different}) == len({resume.key(parts[0], parts[1], when.placed(x, long), None) for x in different}) == 3
for text in ("{", "[]", "[1]", "3", json.dumps([{"prefix": "a", "from": 0, "to": 1}]), json.dumps([{"prefix": "a", "from": 1}]), json.dumps([{"prefix": "a", "from": 1, "to": 0}] * 2), json.dumps([{"prefix": "a", "from": 1, "to": 0, "most_steps": "x"}]),
             json.dumps([{"prefix": "a", "from": 1, "to": 0, "on_own_sound": "x"}]), json.dumps([{"prefix": "a", "from": 1, "to": 0, "on_own_sound": 2, "strength": 0}])):
    save_file(a, bare, metadata={"lora_sets": text})
    try:
        L.specs_of(bare, 1.)
    except ValueError as e:
        assert "bare.safetensors" in str(e), e
    else:
        raise AssertionError(text)
print("LoRA sets: files, steps, samplers, small sizes, report, memory, time and names are right")
