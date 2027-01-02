"""A LoRA 'beside the picture' in whole clips without a card: the picture is the one without it to the last bit and the sound is another, with Small Steps, given pictures and sound, several clips, other samplers, a full card,
Shortcuts, other generations beside it, after a stop and after 'Take it now'. Without a LoRA of its own the second sound is the first. The same for a LoRA that works on MAGI-2's own sound in its steps.
python tests/test_second_sound_clips.py FOLDER [WAY ...], as for test_session.py. WAY: only these of `ways`, or 'rest' for what comes after them. Several at once share the work"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "test_small.py"), encoding="utf-8").read().split("\nwant, given = ")[0]                 # its stand-ins
exec(compile(code.replace("os.path.abspath(__file__)", repr(os.path.join(HERE, "test_small.py"))), "test_small.py", "exec"))
from engine import cancel, early, lora as O, second_sound as Y, shortcuts as Sh

RANK, files, TRUNK = 32, tempfile.mkdtemp(), tempfile.mkstemp()[1]                                 # real files: their size and date are part of a kept clip's name


# ---- stand-ins in which a LoRA changes what the layer does, for the tokens of its kind
def strength(layer, sizes):
    """What the LoRAs do to every token: one number each."""
    some = layer.lora.get("mlp.down_proj")
    return torch.cat([torch.full((n,), float(some.part(kind)[0].sum()) if some else 0.) for kind, n in enumerate(sizes)])[:, None]


def feed_forward_(layer, x, sizes, split=True):
    return x.sin() * (1 + strength(layer, sizes)), torch.cat((x, x[:, :M.HEADS * 512 - D]), 1).clone() if layer.moe and split else None


def second_attention(self, layer, x, mixed, lora):
    """As the stand-in for the clip's attention, with these tokens in the place of its sound."""
    (y, *rest), all_, a = mixed, x.clone(), self.clip.S
    all_[a:a + self.T] = y
    attention(layer, all_, self.clip)
    self.first = all_[a:a + self.T], *rest


def load(specs, trunk, device, log=None):
    """Every file changes the same matrix, by its strengths for picture and sound."""
    out = {}
    for s in specs:
        if s["strength"]:
            picture, sound = O.strengths(s)
            for i in range(LAYERS):
                old = out.get(i, {}).get("mlp.down_proj")
                parts = [torch.full((RANK, 4), x / RANK / 4) for x in (picture, sound, picture)]
                out.setdefault(i, {})["mlp.down_proj"] = O.Lora([(p + (old.part(j)[0] if old else 0), torch.zeros(4, RANK)) for j, p in enumerate(parts)])
    return out


M.feed_forward, Y.Second.attention, O.load = feed_forward_, second_attention, load
M.k.route_all = lambda src, *a: (src.mean(2).T[:, :, None],) * 3                            # every token by itself, not all of a clip together
O.size_gb = session.lora.size_gb = lambda specs, experts=False: .01 * len([s for s in specs if s["strength"]])


def strong(picture=.02, sound=None, name="v3", **more):
    file = os.path.join(files, name + ".safetensors")
    open(file, "a").close()
    return dict(O.spec_of(file, picture, "same" if sound is None else str(sound)), **more)


beside = lambda sound=.05, name="sound", **more: strong(0., sound, name, beside=True, **more)
on_own = lambda sound=.05, **more: beside(sound, last=3, on_own=2., **more)                          # in steps 1 to 3 on MAGI-2's own sound, twice as strong
bits, frames_ = B(1.8, N_), {0: torch.ones(48, 1, H // 16, W // 16), t - 1: -torch.ones(48, 1, H // 16, W // 16)}
three, levels_ = dict(steps_=3, before=(X.Choice(1, .34, None),)), levels
home = Home()
home.session = session.Session()
real, asked, acts, by_hand = M.Model.step, [0, ()], {}, []          # acts: what else happens in which pass. by_hand: not empty: as long as the first LoRAs of a second sound work, its tokens get the clip's own sound here


def step(self, clips, states, level, *args, **more):
    asked[0] += 1
    acts.get(asked[0], int)()
    if asked[0] in asked[1]:
        raise torch.cuda.OutOfMemoryError("made up")
    if by_hand:
        now = float(more.get("schedule_level") or (level.max() if torch.is_tensor(level) else level))
        states = [(*s[:2], s[1]) if len(s) > 2 and now > c.second.stages[1][0] else s for c, s in zip(clips, states)]
    return real(self, clips, states, level, *args, **more)


M.Model.step = step


def run(loras, small=None, frames={}, sound=None, seeds=9, texts_=1, full=(), options={}, **more):
    asked[:] = 0, full
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels_, bits=bits, options=dict(options), loras=loras, trunk=TRUNK)
    text = [texts[i] for i in texts_] if isinstance(texts_, list) else texts[texts_]
    out = work.run(text, seed=seeds, frames=frames, sound=sound, **(dict(small=small_for(seeds, frames=frames, **small)) if small is not None else {}), **more, **settings)
    return out, home.session.report


equal, same = torch.equal, lambda x, y: torch.equal(x[0], y[0])
usual, load_, none = [strong()], Y.load, Y.Own()
none.on_own = True
ways = dict(plain={}, small_steps=dict(small={}), two_small_steps=dict(small=three), first_picture=dict(frames={0: frames_[0]}), scene=dict(small={}, frames=frames_, sound=torch.ones(3, 64)), scene_alone=dict(frames=frames_, sound=torch.ones(3, 64)),
            uni_pc=dict(solver="uni_pc"), uni_pc_small=dict(small={}, solver="uni_pc"), dpmpp_2m=dict(solver="dpmpp_2m"), res_multistep=dict(solver="res_multistep", frames={0: frames_[0]}, sound=torch.ones(3, 64)))
ways = {name: more for name, more in ways.items() if name in sys.argv[2:] or not sys.argv[2:]}
for spare_ in (int(32e9), int(2e9)):                                  # the clip whole on the card, or the model leaves it between two sizes
    torch.cuda.mem_get_info = lambda d, spare_=spare_: (spare_, int(34e9))
    for name, more in ways.items():
        without, _ = run(usual, **more)
        for full in ((), (2,), (N_,)) if spare_ > 3e9 else ((),):     # passes in which the card is full
            Y.load = lambda *a: [(1, {})]                             # a second sound without a LoRA
            twin, _ = run([*usual, beside()], full=full, **more)
            Y.load = load_
            assert same(twin, without) and equal(twin[1], without[1]), (name, full, float((twin[1] - without[1]).abs().max()))
            got, report_ = run([*usual, beside()], full=full, **more)
            assert same(got, without), (name, full, "the picture changed")
            kept = len(more.get("sound", ()))
            assert equal(got[1][:kept], without[1][:kept]) and not torch.isclose(got[1][kept:], without[1][kept:]).all(), name
            assert any("sound.safetensors: strength 0.05 for the sound, beside the picture" in x for x in report_["notes"]), report_["notes"]
            with_it, _ = run([*usual, strong(0., .05, "sound")], full=full, **more)
            assert not same(with_it, without) and not equal(with_it[1], got[1]), name              # as it was before: the picture hears the LoRA
            own_, report_ = run([*usual, on_own()], full=full, **more)                              # a LoRA that works on MAGI-2's own sound
            by_hand.append(True)
            want_, _ = run([*usual, beside(.1, last=3)], full=full, **more)
            by_hand.clear()
            there_, _ = run([*usual, beside(.1, last=3)], full=full, **more)
            assert same(own_, without) and equal(own_[1], want_[1]) and equal(own_[1][:kept], without[1][:kept]) and not equal(own_[1], there_[1]) and not equal(own_[1], without[1]), (name, full)
            assert "sound.safetensors: steps 1 to 3 of 5, on MAGI-2's own sound." in report_["notes"], report_["notes"]
            Y.load = lambda *a: [(1, none)]
            twin, _ = run([*usual, on_own()], full=full, **more)
            Y.load = load_
            assert same(twin, without) and equal(twin[1], without[1]), (name, full, "without a LoRA it is not the own sound")
        print(f"{name}: the picture is the same, the sound is new{' where none was given' if kept else ''}")

if sys.argv[2:] and "rest" not in sys.argv[2:]:
    home.session.close()
    sys.exit()

late = [*usual, dict(beside(), first=4)]                              # from step 4 on
without, _ = run(usual)
got, _ = run(late)
early_, _ = run([*usual, beside()])
assert same(got, without) and not equal(got[1], without[1]) and not equal(got[1], early_[1])
off, _ = run([*usual, strong(0., 0.)])
assert same(off, without) and equal(off[1], without[1])
several = [[strong(.02, name="a"), strong(.03, .01, name="b"), beside(.05), beside(-.02, name="more")], [strong(.02, name="a"), strong(.03, .01, name="b")]]
assert same(run(several[0])[0], run(several[1])[0])
print("from a later step on, and with several LoRAs: ok")
two = dict(seeds=[9, 10], texts_=[1, 0])
got, without = run([*usual, beside()], **two)[0], run(usual, **two)[0]
assert all(same(a, b) and not equal(a[1], b[1]) for a, b in zip(got, without)) and len(got) == 2
print("two clips: ok")

# ---- steps that take the experts' results of an earlier one, also for the second sound
kept, Sh.EXPERT_LAYERS = (Sh.EXPERT_LAYERS, session.EXPERT_LAYERS), range(2, LAYERS)
session.EXPERT_LAYERS = Sh.EXPERT_LAYERS
way = dict(options=dict(shortcuts=Sh.choose("balanced", 2, 4)))
without, _ = run(usual, **way)
Y.load = lambda *a: [(1, {})]
twin, _ = run([*usual, beside()], **way)
Y.load = load_
got, report_ = run([*usual, beside()], **way)
assert [i + 1 for i, row in enumerate(report_["rows"]) if row[0] == 0 == row[1]] == [2, 4], report_["rows"]
assert same(twin, without) and equal(twin[1], without[1]) and same(got, without) and not equal(got[1], without[1]) and not same(without, run(usual)[0])
Sh.EXPERT_LAYERS, session.EXPERT_LAYERS = kept
print("Shortcuts: ok")


# ---- a sampler that leads knows one sound only: as before, and one line says so
def led(loras):
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=steps.schedule(4), bits=B(1.8, 4), loras=loras)

    def drive(call):
        x, y = seeded((48, t, H // 16, W // 16), 9, "base_video", cpu), seeded((a, 64), 9, "base_audio", cpu)
        for i in range(4):
            v, w = call(0, x, y, 1 - i / 4, 1 - i / 4)
            x, y = x - v / 4, y - w / 4
        return x, y
    S.told()
    return work.run([texts[1]], seed=9, drive=drive, **settings), S.told()


got, said = led([*usual, beside()])
assert said.count(Y.INSTEAD) == 1, said
as_ever, said = led([*usual, strong(0., .05, "sound")])
assert same(got, as_ever) and equal(got[1], as_ever[1]) and Y.INSTEAD not in said and not same(got, led(usual)[0])
got, as_ever = led([*usual, on_own()])[0], led([*usual, strong(0., .05, "sound", last=3)])[0]
assert same(got, as_ever) and equal(got[1], as_ever[1])
print("a sampler that leads:", Y.INSTEAD)

# ---- stopped and started again, and ended early
where = tempfile.mkdtemp()


def stop():
    raise KeyboardInterrupt


for more, aside in (({}, beside()), (dict(small={}), beside()), (dict(solver="uni_pc"), beside()), ({}, on_own()), (dict(small={}, solver="uni_pc"), on_own())):
    more = dict(more, options=dict(resume=where))
    whole_, _ = run([*usual, aside], **more)
    for k in (2, 4):
        acts[k] = stop
        try:
            run([*usual, aside], **more)
            raise SystemExit("did not stop")
        except KeyboardInterrupt:
            acts.clear()
        assert len(os.listdir(where)) == 1
        home.session.close()
        home.session = session.Session()
        other_, _ = run([*usual, strong(0., .05, "sound")], **more)    # another clip: it does not go on from those steps
        assert asked[0] == N_ and not equal(other_[1], whole_[1])
        got, _ = run([*usual, aside], **more)
        assert same(got, whole_) and equal(got[1], whole_[1]) and asked[0] == N_ + 1 - k and not os.listdir(where), (more, k, asked)
    clips = {}
    for name, loras in dict(without=usual, beside=[*usual, aside]).items():
        with early.offer(N_) as one:
            acts[3] = lambda: early.take(one.run_id)
            clips[name], _ = run(loras, **dict(more, options=dict(resume=False)))
            acts.clear()
            assert one.taken == 3
    assert same(clips["beside"], clips["without"]) and not equal(clips["beside"][1], clips["without"][1])
print("stopped in steps 2 and 4 and started again: the same clip. Ended after step 3: the picture is the one without the LoRA too")
clips = {}
for name, loras in dict(without=usual, beside=[*usual, beside()]).items():
    with cancel.ClipCancel(2) as ctl:
        acts[3] = lambda: ctl.request(0)
        clips[name], = (x for x in run(loras, **two)[0] if x is not None)
        acts.clear()
assert same(clips["beside"], clips["without"]) and not equal(clips["beside"][1], clips["without"][1])
print("one of two clips stopped: the picture of the other is the one without the LoRA too")
home.session.close()

# ---- other generations beside it
jobs = dict(a=lambda home: euler(home, 0, B(1.8, 4), number=4, loras=[*usual, beside()]), b=lambda home: euler(home, 0, B(1.8, 4), number=4, loras=usual), c=lambda home: euler(home, 1, B(1.8, 4), number=4, loras=[*usual, beside(-.03)]),
            d=lambda home: euler(home, 1, B(1.8, 4), number=4, loras=[*usual, beside()], frames={0: torch.ones(48, 1, 3, 4)}, sound=torch.ones(3, 64)), e=lambda home: second_order(home, 1, B(1.8, 4), loras=[*usual, beside()]),
            f=lambda home: in_small(home, [*usual, beside()]), g=lambda home: euler(home, 0, B(1.8, 4), number=4, loras=[*usual, strong(0., .05, "sound")]), h=lambda home: euler(home, 0, B(1.8, 4), number=4, loras=[*usual, on_own()]), i=lambda home: in_small(home, [*usual, on_own()]))


def second_order(home, text, bits, **more):
    work, settings = home._begin(width=64, height=48, seconds=.5, levels=steps.schedule(4), bits=bits, **more)

    def drive(call):
        c = M.Clip(probe, texts[0], 64, 48, .5, 7, FPS, None)
        x, y = c.video.clone(), c.audio.clone()
        for i in range(4):
            v, w = call(0, x, y, 1 - i / 4, 1 - i / 4)
            x, y = x - v / 4, y - w / 4
        return x, y
    return work.run([texts[text]], seed=7, drive=drive, **settings)


def in_small(home, loras):
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels_, bits=bits, loras=loras)
    return work.run(texts[1], seed=9, small=small_for(9), **settings)


def nothing_left():
    for layer in layers.values():
        layer.lora = {}


truth = {}
for n in jobs:
    nothing_left()
    truth[n] = alone(n)
S.told()                                                             # the nodes put these lines into the report of each run
assert same(truth["a"], truth["b"]) and not equal(truth["a"][1], truth["b"][1]) and not same(truth["g"], truth["b"]) and same(truth["h"], truth["b"]) and len({float(truth[x][1].sum()) for x in "abh"}) == 3
together_ = lambda names, **more: [nothing_left(), together(names, **more)][1]
every = lambda results, names: len(results) == len(names) and all(equal(x, y) for r, n in zip(results, names) for x, y in zip(r, truth[n]))
for names, at_once in ((["a"], 0), (["a", "b"], 0), (["b", "a", "c"], 0), (["d", "a", "c", "b"], 2), (["f", "a"], 0), (["g", "a"], 1), (["a", "e", "b"], 0), (["a", "h", "b"], 0), (["i", "h"], 0)):
    results, said = together_(names, at_once=at_once)
    assert every(results, names), (names, [[equal(x, y) for x, y in zip(r, truth[n])] for r, n in zip(results, names)])
    assert (Y.INSTEAD in said) == ("e" in names), said
print("other generations beside it, with and without it: each as alone")
print("A LoRA beside the picture: ok")
