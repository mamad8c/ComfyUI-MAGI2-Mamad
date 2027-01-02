"""LoRA files without a card: names, alpha, strength, several in a row, wrong files, and the arithmetic against merged matrices."""
import os, sys, tempfile
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import lora as L

torch.set_num_threads(1)
torch.manual_seed(1)
path, cpu, layer, special = os.path.join(tempfile.mkdtemp(), "lora.safetensors"), torch.device("cpu"), "block.layers.7.mlp.shared_down_proj", "block.layers.0.attention.linear_qkv"


class Trunk:
    at = {layer + ".weight": ("I8", [6144, 2048], 0, 0), special + ".weight": ("I8", [30720, 6144], 0, 0)}


def load(tensors, *strengths, meta=None):
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata=meta)
    return L.load([dict(path=path, strength=s) for s in strengths or (1.,)], Trunk, cpu)


def gives(result, x, i=7, part="mlp.shared_down_proj", rows=6144, sizes=None):
    sizes, lora = sizes or [len(x), 0, 0], result[i][part]
    return lora.up(lora.down(x, sizes), torch.zeros(len(x), rows), sizes)


near = lambda a, b: float((a - b).norm() / b.norm()) < .01
a, b, x = torch.randn(8, 2048).bfloat16(), torch.randn(6144, 8).bfloat16(), torch.randn(5000, 2048)
want = x @ a.float().T @ b.float().T
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}), x), want)
for down, up in L.FORMS:
    for prefix in ("", *L.PREFIXES):
        assert near(gives(load({prefix + layer + down: a, prefix + layer + up: b}), x), want), (prefix, down)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b, layer + ".alpha": torch.tensor(4.)}, 2.), x), want)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}, 2., meta={"lora_alpha": "4"}), x), want)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}, .25, .75), x), want)
assert load({layer + ".lora_A": a, layer + ".lora_B": b}, 0.) == {} == load({layer + ".lora_A": a, layer + ".lora_B": b * 0})

a, b, x, sizes = torch.randn(3, 4, 6144), torch.randn(3, 10240, 4), torch.randn(90, 6144), [50, 30, 10]
want = torch.cat([y @ p.T @ q.T for y, p, q in zip(x.split(sizes), a, b)])
assert near(gives(load({special + ".lora_A": a, special + ".lora_B": b}), x, 0, "attention.linear_qkv", 10240, sizes), want)
want = torch.cat([y @ a[0].T @ q.T for y, q in zip(x.split(sizes), b)])
assert near(gives(load({special + ".lora_A": a[0], special + ".lora_B": b.reshape(-1, 4)}), x, 0, "attention.linear_qkv", 10240, sizes), want)

for wrong in ({"blocks.0.q.lora_A": torch.ones(4, 8), "blocks.0.q.lora_B": torch.ones(8, 4)}, {layer + ".lora_A": torch.ones(4, 8), layer + ".lora_B": torch.ones(6144, 4)},
              {"block.layers.7.mlp.moe_mlp.W_down.3.lora_A": torch.ones(4, 8), "block.layers.7.mlp.moe_mlp.W_down.3.lora_B": torch.ones(512, 4)}):
    try:
        load(wrong)
    except ValueError as e:
        print("refused:", e)
    else:
        raise AssertionError(list(wrong))
from engine import settings as S
S.told()
mixed = load({layer + ".lora_A": torch.ones(4, 2048), layer + ".lora_B": torch.ones(6144, 4), special + ".lora_A": torch.ones(4, 8), special + ".lora_B": torch.ones(10240, 4)})
said = S.told()
assert list(mixed) == [7] and "1 matrices of" in said[0] and "left out" in said[0], (list(mixed), said)          # what fits is used
name = "block.layers.9.mlp.moe_mlp.W_down.777"
heads = load({name + ".lora_A": torch.ones(4, 2048), name + ".lora_B": torch.ones(512, 4)})[9]["experts"].heads
assert list(heads) == [3] and heads[3][0] == [9]

# skip_layers
assert L.layer_shares("") == ((), ()) and L.layer_shares(" 0,1, 38-39") == L.layer_shares("0-1 38 39") == ((0, 1, 38, 39), ())
assert L.layer_shares("0,1,38:0.5") == ((0, 1), ((38, .5),)) and L.layer_shares("2-4: .5, 3, 4:1, 7:0") == ((3, 7), ((2, .5),))          # the last word counts
assert L.layer_shares("40") == ((), ()) and L.layer_shares("38-50") == ((38, 39), ())              # beyond the last layer: left out, and said
for text in ("-1", "3-1", "a", "1-", "0.5", "38:", "38:x", "autos"):
    try:
        L.layer_shares(text)
    except ValueError as e:
        assert "skip_layers" in str(e)
    else:
        raise AssertionError(text)
class Two:
    at = {f"block.layers.{i}.attention.linear_proj.weight": ("I8", [6144, 6144], 0, 0) for i in (3, 30)}


part = lambda i: {f"block.layers.{i}.attention.linear_proj.lora_A": torch.ones(4, 6144), f"block.layers.{i}.attention.linear_proj.lora_B": torch.ones(6144, 4)}
save_file({**part(3), **part(30), name + ".lora_A": torch.ones(4, 2048), name + ".lora_B": torch.ones(512, 4)}, path)
said, spec = [], dict(path=path, strength=1.)
get = lambda **more: L.load([dict(spec, **more)], Two, torch.device("cpu"), said.append)
assert sorted(get()) == sorted(get(skip=())) == [3, 9, 30] and said[0] == said[1] and sorted(get(skip=(3,))) == [9, 30] and sorted(get(skip=(9, 30))) == [3]          # 3 is not 30
assert said[2].endswith("1 left out in the layers 3") and L.size_gb([dict(spec, skip=(3,))]) == L.size_gb([spec]) / 2 and L.size_gb([dict(spec, skip=(9,))], True) == 0
from engine import estimate
assert [estimate.lora(path, 1., skip)["matrices"] for skip in ((), (3,), (3, 30))] == [2, 1, 0]
S.told()
get()
assert not S.told()                                                  # everything is used: nothing to say
assert get(skip=(3, 9, 30)) == {} and "leaves nothing of" in S.told()[0]
save_file({**part(3), "block.layers.3.attention.linear_proj.dora_scale": torch.ones(6144), "text.q.lora_A": torch.ones(4, 8), "text.q.lora_B": torch.ones(8, 4)}, path)
assert list(get()) == [3]
rest = S.told()
assert len(rest) == 1 and "1 matrices for other layers and 1 tensors of other kinds are not used, such as text.q" in rest[0], rest

# a strength of its own for the sound, and a share for single layers
spec_of, sizes = L.spec_of, [50, 30, 10]
assert spec_of("x", .8) == spec_of("x", .8, "Same ") == spec_of("x", .8, "0.8") == spec_of("x", .8, "") == dict(path="x", strength=.8, skip=())
assert spec_of("x", .5, "1") == dict(path="x", strength=.5, skip=(), kinds=(.5, 1.)) and spec_of("x", 0., "0,7")["strength"] == .7 and not spec_of("x", 0.)["strength"]
for text in ("loud", "101", "nan", "1 2"):
    try:
        L.sound_number(text)
    except ValueError as e:
        assert "sound_strength" in str(e) and text in str(e)
    else:
        raise AssertionError(text)
plain, wide, three = "block.layers.7.mlp.shared_down_proj", "block.layers.7.attention.linear_qkv", "block.layers.0.attention.linear_qkv"


class All:
    at = {plain + ".weight": ("I8", [6144, 2048], 0, 0), wide + ".weight": ("I8", [10240, 6144], 0, 0), three + ".weight": ("I8", [30720, 6144], 0, 0)}


files = [path, path + "2"]
for file, rank in zip(files, (8, 4)):                                 # two LoRAs of different rank
    save_file({plain + ".lora_A": torch.randn(rank, 2048).bfloat16(), plain + ".lora_B": torch.randn(6144, rank).bfloat16(), wide + ".lora_A": torch.randn(rank, 6144).bfloat16(),
               wide + ".lora_B": torch.randn(10240, rank).bfloat16(), three + ".lora_A": torch.randn(3, rank, 6144).bfloat16(), three + ".lora_B": torch.randn(3, 10240, rank).bfloat16()}, file)
inputs = {plain: torch.randn(90, 2048), wide: torch.randn(90, 6144), three: torch.randn(90, 6144)}


def adds(specs, name):
    """What all tokens get, on the two ways of the engine: down() and up(), and for the queries down() and the one B for all tokens."""
    _, _, i, part = name.split(".", 3)
    lora, x = L.load(specs, All, cpu)[int(i)][part], inputs[name]
    rows, h = 6144 if name == plain else 10240, lora.down(x, sizes)
    out = lora.up(h, torch.zeros(90, rows), sizes)
    if name == wide:
        assert torch.equal(out, L.k.lora_out(h, lora.part()[1], torch.zeros(90, rows)))
    if name == plain:                                                # a long clip computes the first half in pieces that don't know their kind of token
        assert torch.equal(h, torch.cat([lora.down(x[a:a + 45], [45, 0, 0]) for a in (0, 45)]))
    one = torch.cat([L.k.lora_out(L.k.lora_in(y, lora.part(j)[0]), lora.part(j)[1], torch.zeros(len(y), rows)) for j, y in enumerate(x.split(sizes))])          # the way of the feed-forward matrices
    assert near(one, out)
    return out


for name in inputs:
    alone = [adds([dict(path=file, strength=1.)], name) for file in files]
    old, new = adds([dict(path=files[0], strength=.8, skip=()), dict(path=files[1], strength=.3, skip=())], name), adds([spec_of(files[0], .8), spec_of(files[1], .3, "0.3")], name)
    assert torch.equal(old, new)                                    # the default: the same bits as before
    for (p, s), (q, t) in (((.55, 1.), (.3, .3)), ((0., 1.), (.3, -.5)), ((.8, 0.), (0., .5)), ((0., .7), (0., 0.))):
        got = adds([spec_of(files[0], p, str(s)), spec_of(files[1], q, str(t))], name).split(sizes)
        for kind, (a, b) in enumerate(((p, q), (s, t), (p, q))):
            want = [y.split(sizes)[kind] for y in alone]
            want = a * want[0] + b * want[1]
            assert near(got[kind], want) if a or b else not got[kind].any(), (name, p, s, q, t, kind)
    video, sound, text = adds([spec_of(files[0], .8, "1")], name).split(sizes)
    same = adds([spec_of(files[0], .8)], name).split(sizes)
    assert torch.equal(video, same[0]) and torch.equal(text, same[2]) and near(sound, 1.25 * same[1])          # only the sound changes
    half = adds([spec_of(files[0], .8, "1", "7:0.5,0:0.5")], name)
    assert near(half, .5 * torch.cat((video, sound, text)))
assert sorted(L.load([spec_of(files[0], .8, "same", "0")], All, cpu)) == [7]
one, two = L.size_gb([spec_of(files[0], .8)]), L.size_gb([spec_of(files[0], .8, "1")])
assert one < two < 2 * one and L.size_gb([spec_of(files[0], 0.)]) == 0 < L.size_gb([spec_of(files[0], 0., "1")])

# auto, by the file's own words or its name
assert spec_of(files[0], 1., layers="auto")["skip"] == ()
for name, meta, skip in (("magi2_dmd2_v3_4-6step_WIP_g0042.safetensors", None, (0, 1)), ("my.safetensors", {"method": "dmd2_4step", "version": "v4"}, (0, 1)), ("magi2_dmd2_v30.safetensors", None, ())):
    file = os.path.join(os.path.dirname(path), name)
    save_file({"a": torch.ones(1)}, file, metadata=meta)
    spec = spec_of(file, .5, "1", "auto, 38:0.5")
    assert spec["skip"] == skip and spec["shares"] == ((38, .5),), name
    files.append(file)
assert all(map(L.few_steps, (*files[2:], "/x/Ludicrous.safetensors", "/x/magi2_4step_v1.safetensors"))) and not any(map(L.few_steps, (files[0], "/x/style_2000_steps.safetensors", "/x/style-500steps.safetensors", "/x/style_epoch3_step1200.safetensors", "/x/style_v2-step-800.safetensors", "", None)))
from engine import when
from engine.steps import schedule
say = lambda *a: when.lines([spec_of(*a)], schedule(6)[0])
name = os.path.basename(files[2])
assert say(files[2], .55, "1", "auto,38:0.5") == [f"{name}: strength 0.55 for the picture, 1 for the sound; without layers 0-1; layers 38 at 0.5 times the strength."]
assert say(files[2], .8) == say(files[2], .8, "same", "0,1") == say(files[2], 0.) == [] and "no harmful layers" in say(files[4], 1., "same", "auto")[0]
assert when.working([spec_of(files[2], 0., "1")], schedule(6)[0]) == [True] * 6          # for the sound only: it works
sound, both = spec_of(files[2], 0., "1", first=5), spec_of(files[2], .5, "1", first=5)      # and leaves the picture's steps as they are: their length and their bits
assert when.short_steps([sound]) == 0 and when.short_steps([both]) == when.short_steps([both, sound]) == 4
assert S.least_bits(None, schedule(8)[0], [sound]) == [1] * 8 and S.least_bits(None, schedule(8)[0], [sound, both]) == [1] * 4 + [2] * 4

# experts have one strength
save_file({**part(3), "block.layers.9.mlp.moe_mlp.W_down.777.lora_A": torch.ones(4, 2048), "block.layers.9.mlp.moe_mlp.W_down.777.lora_B": torch.ones(512, 4)}, path)
S.told()
assert sorted(L.load([spec_of(path, .5, "1")], Two, cpu)) == [3, 9] and "also changes experts" in S.told()[0]
assert sorted(L.load([spec_of(path, 0., "1")], Two, cpu)) == [3] and S.told()
L.load([spec_of(path, .5)], Two, cpu)
assert not S.told()
from engine import session
keys = {session._named([spec_of(path, *a)]) for a in ((.5,), (.5, "1"), (.5, "2"), (.5, "same", "3:0.5"), (.5, "same", "3:0.7"))}
assert len(keys) == 5                                                # a changed value loads the LoRA again
for file in files:
    os.remove(file)

# the fewest bits per expert
from engine import settings as S
from engine.loader import Plan
from engine.steps import schedule
one, few, many = [dict(path="", strength=1.)], schedule(6)[0], schedule(16)[0]
rule = lambda *a, **k: S.least_bits(*a, **k)[0]
assert [rule(None, few, one), rule(None, schedule(9)[0], one), rule(None, schedule(10)[0], one), rule(None, many, one), rule(None, few, []), rule(None, few, one, True), rule(4, many, [])] == [2, 2, 1, 1, 1, 1, 4]
assert rule(None, [v for v in few for _ in "12"], one) == 2 and rule(None, many[8:], one) == 1                  # two passes per step; the second half of a clip
bits, error, weight = [1., 2., 4.], torch.rand(3, 32).sort(0, descending=True)[0], torch.rand(2, 3)
plans = [Plan(bits, error, weight, [1.58, 2.25], least=least) for least in (None, [1, 1], [2, 2], [4, 4])]
for r in range(2):
    levels = []
    for plan in plans:
        plan.coming = {i: None for i in range(2)} if r else {}
        plan.learn = lambda i: None
        plan.begin(r)
        levels.append(plan.level.clone())
    assert torch.equal(levels[0], levels[1]) and levels[0].min() == 0 and levels[2].min() == 1 and levels[3].min() == 2
    assert plans[2].margins(0)[0][0][1] == 50. and torch.tensor(plans[1].margins(0))[..., 1].max() < 50
print("all right")
