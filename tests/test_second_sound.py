"""A second sound beside the picture, without a card: the real Model.step and its version in pieces on four small made-up layers, with every kernel as a formula in 64 bits that rounds to INT8 like the real one.
Without a LoRA of its own the second sound is the first to the last bit, with one the picture stays as it was. python tests/test_second_sound.py"""
import copy, os, sys
from types import SimpleNamespace as N
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import layout
layout.WIDTH = 512                                                   # a narrow model, since no card helps: 7 minutes with 4 threads on a busy server
from engine import against as A, experts as X, kernels as k, lora as O, model as M, nearby, parts as P, second_sound as Y, selftest as T, steps, when
from engine.references import Latents

torch.set_num_threads(4)
W, D, gen = M.WIDTH, torch.float64, torch.Generator().manual_seed(1)
rand, equal = (lambda *s: torch.randn(s, generator=gen)), lambda a, b: a.shape == b.shape and torch.equal(a, b)
rms, off = (lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)), lambda a, b: float((a.double() - b.double()).norm() / b.double().norm())
HADAMARD = (T._turn(torch.eye(256)) * 16).round().to(torch.int8)


def product(a, b, bits=(14, 14)):
    """a @ b.mT of numbers that are rounded first, so that the sums are exact: however many rows it has, every row comes out the same."""
    a, b = (x.double() if x.dtype == torch.int8 and not n else (x.double() * 2 ** n).round() for x, n in zip((a, b), bits))
    return (a @ b.mT) / 2 ** sum(bits)


turn = lambda x: product(x.reshape(-1, 256), HADAMARD.T, (24, 0)).view(x.shape) / 16


# ---- the kernels
def int8(x, dims):
    s = (x.abs().amax(dims, keepdim=True).clamp_min(1e-30) / 127).float()
    return (x / s).round().clamp(-127, 127).to(torch.int8), s


def quant_in(x, norm=None, sizes=None):
    y, start = rms(x.double()), 0
    for kind, n in enumerate(sizes):
        y[start:start + n] *= norm[kind if len(norm) > 1 else 0]
        start += n
    q, s = int8(turn(y), 1)
    return q, s[:, 0]


def quant_blocks(x, G=1024):
    q, s = int8(turn(x.double()).view(len(x), -1, G), 2)
    return q.flatten(1), s[:, :, 0]


def mm8(xq, sx, w, sw, out=None, dst=None, bm=None, **more):
    sx = sx.view(len(xq), -1)
    assert xq.shape[1] <= 1024 * sx.shape[1]                         # so many products of 8 bits have an exact sum in 32 bits, which are quicker
    y = sum((a.float() @ b.float().T).double() * sx[:, i:i + 1].double() for i, (a, b) in enumerate(zip(xq.chunk(sx.shape[1], 1), w.chunk(sx.shape[1], 1)))) * sw.double()
    return out.add_(y.to(out.dtype)) if out is not None else dst.copy_(y) if dst is not None else y.bfloat16()


def norm_rope(raw, offset, heads, w, rope, out, start):
    y = rms(raw[:, offset:offset + heads * 128].double().view(-1, heads, 128)) * w
    s, c = (rope[start:start + len(raw), None, part].double() for part in (slice(0, 48), slice(48, 96)))
    a, b = y[..., :48], y[..., 48:96]
    out[:, start:start + len(raw)] = torch.cat((a * c - b * s, b * c + a * s, y[..., 96:]), 2).transpose(0, 1).to(out.dtype)


def lora_in(x, a, norm=None):
    assert len(a) % 32 == 0
    return product(x if norm is None else rms(x.double()) * norm, a).float()


def lora_out(h, b, out):
    assert h.shape[1] == b.shape[1]
    return out.add_(product(h, b, (12, 20)).to(out.dtype))


def tiles(x):
    """One scale for 128 tokens, which stand together from a multiple of 128 on."""
    q, s = int8(torch.nn.functional.pad(x.double(), (0, 0, 0, -x.shape[1] % 128)).view(len(x), -1, 128, 128), (2, 3))
    return q, s[:, :, 0, 0]


def quantise(x, mode):
    q, s = int8(torch.nn.functional.pad(x.double(), (0, 0, 0, -x.shape[1] % 128)), 2)
    return q, s[:, :, 0]


def pack(x, values):
    if not values:
        return tiles(x)
    q, s = int8(x.double(), 1)
    return torch.nn.functional.pad(q, (0, 0, 0, -x.shape[1] % 128)).view(len(x), -1, 128, 128), s[:, 0]


def turned(xq, sx, w, sw, norm, rope, lora, rows, heads):
    raw, out = mm8(xq, sx, w[rows], sw[rows]), torch.empty(heads, len(xq), 128, dtype=torch.bfloat16)
    norm_rope(lora_out(lora[0], lora[1][rows], raw) if lora else raw, 0, heads, norm, rope, out, 0)
    return out


queries8 = lambda xq, sx, w, sw, norm, rope, lora=None: quantise(turned(xq, sx, w, sw, norm, rope, lora, slice(0, 8192), 64), 0)
keys8 = lambda xq, sx, w, sw, norm, rope, lora=None: tiles(turned(xq, sx, w, sw, norm, rope, lora, slice(8192, 9216), 8))


def values16(xq, sx, w, sw, lora=None):
    v = mm8(xq, sx, w[9216:], sw[9216:])
    return lora_out(lora[0], lora[1][9216:], v) if lora else v


def attend_part(q, sq, key, sk, v, sv, sinks, T_, gate, whole=False):
    rows = len(gate)                                                 # whole: on RTX 50, whole clips and pieces are rounded in different ways
    key, v = (key.double() * sk.double()[:, :, None, None]).flatten(1, 2)[:, :T_], v.double().flatten(1, 2)[:, :T_] * sv.double()[:, None]
    q = (q[:, :rows].double() * sq[:, :rows, None]).reshape(8, 8 * rows, 128)             # 8 heads share one head of keys and values
    score = torch.cat((product(q, key, (18, 18)) / 128 ** .5, sinks.double().view(8, 8, 1).expand(8, 8, rows).reshape(8, -1, 1)), 2)
    out = product(score.softmax(2)[..., :-1], v.mT, (24, 16 if whole else 8)).view(64, rows, 128) * torch.sigmoid(gate.double()).T[:, :, None]
    return out.transpose(0, 1).flatten(1).bfloat16()


def gated_up_lora(xq, sx, w, sw, lora=None, after=None):
    y = mm8(xq, sx, w, sw).double()
    g, u = (y + product(*lora, (12, 20)) if lora else y).chunk(2, 1)
    y = g.clamp(max=7) * torch.sigmoid(1.702 * g.clamp(max=7)) * (u.clamp(-7, 7) + 1)
    return (turn(y), None), None if after is None else product(y, after).float()


def down(a, wa, sa, b=None, wb=None, sb=None, out=None, **more):
    y = sum(product(x[0], w, (16, 0)) * s.double() for x, w, s in ((a, wa, sa), (b, wb, sb)) if x)
    return y.bfloat16() if out is None else out.copy_(y)


def mix(s, last=None, nxt=None, sizes=None, first=None):
    plain = s.double().view(len(s), 4, W)
    for out, post, res in (z for z in (first, last) if z):
        res = res.double().view(-1, 4, 4)
        plain = (sum(res[:, :, j, None] * plain[:, j, None] for j in range(4)) + post.double()[:, :, None] * out.double()[:, None]).bfloat16().double()
    if last:
        s.copy_(plain.flatten(1))
    if nxt is None:
        return (torch.empty(0),) * 3
    flat, (proj, bias) = plain.flatten(1) * torch.rsqrt(plain.square().mean((1, 2)) + 1e-6)[:, None], nxt
    h = torch.cat([product(flat[rows], proj[kind]) for kind, rows in T._spans(sizes if len(proj) > 1 else [len(s)])]) + bias
    m = h[:, 8:].view(-1, 4, 4).softmax(2) + 1e-12
    for _ in range(20):
        m = m / (m.sum(1, keepdim=True) + 1e-12)
        m = m / (m.sum(2, keepdim=True) + 1e-12)
    return (torch.sigmoid(h[:, :4, None]) * plain).sum(1).bfloat16(), (2 * torch.sigmoid(h[:, 4:8])).float(), m.flatten(1).float()


kernels = dict(quant_in=quant_in, quant_blocks=quant_blocks, mm8=mm8, norm_rope=norm_rope, lora_in=lora_in, lora_out=lora_out, quantise=quantise, pack=pack, queries8=queries8, keys8=keys8, values16=values16, attend_part=attend_part,
               gates=lambda x, p, out: out.copy_(product(rms(x.double()), p)), attend8=lambda packed, sinks, t, gate=None: attend_part(*packed, sinks, t, gate, True),
               attention8=lambda q, key, v, sinks, gate=None: attend_part(*quantise(q, 0), *pack(key, False), *pack(v, True), sinks, q.shape[1], gate, True),
               qkv8=lambda xq, sx, w, sw, a, b, rope, lora=None: (*queries8(xq, sx, w, sw, a, rope, lora), *keys8(xq, sx, w, sw, b, rope, lora), *pack(values16(xq, sx, w, sw, lora).view(len(xq), 8, 128).transpose(0, 1), True)),
               gated_up=lambda xq, sx, w, sw: gated_up_lora(xq, sx, w, sw)[0], gated_up_lora=gated_up_lora, down=down, mix=mix, route_all=lambda src, *a: (src.double().mean(2).T,) * 3)
for name, f in kernels.items():
    assert hasattr(k, name), name
    setattr(k, name, f)


# ---- the experts: every token gets something of its own from all 16 heads
def expert(weights, x):
    return torch.tanh(x.double() * weights).to(x.dtype)


def add_head(weights, src, h, tok, w, counts, sizes):
    src[:, h] = expert(weights, src[:, h])
    return torch.stack([y.float().square().view(len(y), 2, 256).sum((0, 1)) for y in src[:, h].split(sizes)])


X.add_head, X.quantise, X.decode_planes = add_head, lambda x: (x.clone(), torch.ones(len(x))), lambda *a: .7
X.apply = lambda weights, x, tok, w, counts, _into=None, **more: _into.copy_(expert(weights, x))
k.cuda = lambda name: lambda *a: None
P.energies_grouped = lambda calls, sizes: torch.zeros(3, 256)


# ---- four layers: kinds of their own or one matrix for all, with experts or without, and LoRAs for the clip
def layer(i, moe, mods):
    f = T._layer(gen, moe, mods)
    f.i, f.router, f.bias = i, None, None
    f.mixers = [(torch.randn((mods, 24, 4 * W), generator=gen) / (4 * W) ** .5, torch.randn(24, generator=gen) * .1) for _ in range(2)]
    return f


layers = {i: layer(i, *about) for i, about in enumerate(((False, 3), (True, 1), (True, 1), (False, 3)))}
M.LAYERS = P.LAYERS = len(layers)
MATRICES = {"attention.linear_qkv": "qkv", "attention.linear_proj": "proj", "mlp.split_linear": "split", "mlp.merge_linear": "merge"}


def matrix(f, name):
    if name in MATRICES:
        return getattr(f, MATRICES[name], None)
    extra, up = name.startswith("mlp.modality"), name.endswith("gate_up_proj")
    return f.ffn[extra][0 if up else 1] if extra + 1 <= len(f.ffn) and f.moe == ("shared" in name or extra) else None


def some_lora(rank, size, kinds=1, only=None, without=()):
    """{layer: {part: Lora}} for every matrix but those of `without`. kinds: 3 gives every kind of token its own. only: the strengths of picture and text, and of the sound."""
    out = {}
    for i, f in layers.items():
        out[i] = {}
        for name in ("attention.linear_qkv", "attention.linear_proj", "mlp.shared_gate_up_proj", "mlp.shared_down_proj", "mlp.modality_gate_up_proj", "mlp.modality_down_proj", "mlp.gate_up_proj", "mlp.down_proj", "mlp.split_linear", "mlp.merge_linear"):
            m = matrix(f, name)
            if m is not None and name not in without:
                rows, columns = m.parts[0][0].shape
                pair = lambda: (rand(rank, columns), rand(rows, rank) * (size * float(m.parts[0][1].mean()) * 52))
                one = m.mods == 1                                    # as lora.load() gives them
                if only:
                    a, b = pair()
                    out[i][name] = O._together([(a[None], b[None], *only)], name, torch.device("cpu")) if one else O._together([(a.expand(3, *a.shape), b.expand(3, *b.shape), *only)], name, torch.device("cpu"))
                else:
                    out[i][name] = O.Lora([tuple(x.bfloat16() for x in pair()) for _ in range(1 if one else kinds)])
    return out


embed, final = {n: (rand(4 * W, w) / 9, rand(4 * W) * .1) for n, w in (("video", 48), ("audio", 64), ("text", 5120))}, [rand(n, 4 * W) / 9 for n in (48, 64)]
prompt, other, seen, passed = rand(37, 5120) / 9, rand(12, 5120) / 9, [], []


def model(loras, pieces=None):
    m = object.__new__(M.Model)
    m.device, m.text, m.energy, m.embed, m.final, m.layers, m.shuttle, m.look, m.parts = torch.device("cpu"), {}, {}, dict(embed), final, layers, None, lambda i: None, pieces
    for i, f in layers.items():
        f.lora = (loras or {}).get(i, {})
    return m


def parts_of(piece, waiting=0):
    return P.Parts(piece, waiting, "cpu", lambda size: N(data=torch.empty(size, dtype=torch.uint8), size=size, close=lambda: None), stream_int10=False)


class Plan:
    saw = lambda self, layer, energy: seen.append(energy)
    note = lambda self, layer, h, found: passed.append([x is not None for x in found])


loader, SIZE, LEVEL = N(get=lambda at: dict(level=1, decode=lambda: .7), release=lambda: None), (128, 80, 1.2), .9


def run(own=None, loras=None, pieces=None, refs=None, sound=None, level=LEVEL, clips=1, options={}, near=None, dress=None, times=None):
    """One pass. own: the LoRAs of the second sound, None: there is none, {}: one without a LoRA. sound: the state of the second sound, usually that of the first."""
    seen.clear(), passed.clear()
    m, every = model(loras, pieces), [prompt * (1 + .5 * i) for i in range(clips)]
    m.project(*every, *A.texts(options, every))
    row = [M.Clip(m, t, *SIZE, 7 + i, refs=refs) for i, t in enumerate(every)]
    for c in row:
        A.give(m, c, options, c.words)
        if near:
            nearby.give(c, near, 12.5)
        if own is not None:
            Y.give(c, [(1, own)], (1., 0.))
        if dress:
            dress(c)
    states = [(c.video, c.audio, *([c.audio.clone() if sound is None else sound] if own is not None else [])) for c in row]
    out = m.step(row, states, level, level if times is None else times(row[0]), Plan(), loader, lambda: None)
    assert passed == [[True] * clips] * 32, passed                    # the plan for the experts follows the clips alone
    return out, row


same = lambda a, b: all(equal(x, y) for one, two in zip(a, b) for x, y in zip(one[:2], two[:2]))
with torch.no_grad():
    refs = Latents(images=[rand(48, 1, 5, 7)], audios=[rand(9, 64)], audio_parents=[-1])
    last = dict(without=("mlp.merge_linear",))                        # in pieces, four quarters of its input are added in 32 bits: the same clip but for the last bit
    usual = {"no LoRA in the clip": None, "one for all kinds": some_lora(32, .03, **last), "one for each kind": some_lora(64, .02, 3, **last), "one with other strengths for the sound": some_lora(32, .05, only=(.4, .8), **last)}
    mine = some_lora(32, .03)
    for name, loras in usual.items():
        plain, (clip,) = run(None, loras)
        assert clip.S % 128 and clip.S // 128 < (clip.S + clip.A) // 128 and len(plain[0]) == 2, (clip.S, clip.A)       # the sound shares blocks of keys with the picture and the words
        ways = {"whole": {}, "in pieces": dict(pieces=parts_of(128))} | ({"in pieces that wait in RAM": dict(pieces=parts_of(256, 999)), "in one piece": dict(pieces=parts_of(4096))} if name == "one for each kind" else {})
        for way, more in ways.items():
            alone, _ = run(None, loras, **more)
            fresh = way in ("whole", "in pieces")                     # RTX 50 rounds differently in pieces, so that is another clip, but the same one for pieces of any size
            want = alone if fresh else want
            assert same(alone, want) and (way != "whole" or same(alone, plain)), (name, way, "other pieces make another clip")
            twin, _ = run({}, loras, **more)
            assert same(twin, alone) and equal(twin[0][2], alone[0][1]), (name, way, off(twin[0][2], alone[0][1]))
            new, _ = run(mine, loras, **more)
            assert same(new, alone), (name, way, "the picture heard the second sound")
            far = off(new[0][2], alone[0][1])
            first = new[0][2] if fresh else first
            assert .02 < far and equal(new[0][2], first), (name, way, far, off(new[0][2], first))
            moved, _ = run(mine, loras, sound=plain[0][1] * .5, **more)           # once both sounds have gone their own ways
            assert same(moved, alone) and not equal(moved[0][2], new[0][2])
            kept = moved[0][2] if fresh else kept
            assert equal(moved[0][2], kept), (name, way)
        print(f"{name}: without a LoRA the second sound is the first, with one it moves by {far:.2f}; picture and first sound stay the same to the bit, whole and in pieces")

    # the numbers themselves: the same attention and feed-forward by formula, for a clip whose sound alone has both LoRAs
    m = model(loras := usual["one for all kinds"])
    m.project(prompt)
    clip = M.Clip(m, prompt, *SIZE, 7)
    second = Y.Second(clip, mine)
    a, b = clip.S, clip.S + clip.A
    for i, f in layers.items():
        x, y = rand(clip.T, W).bfloat16(), rand(clip.A, W).bfloat16()
        before, lora = x.clone(), second.lora(i, f.lora)
        second.attention(f, x, (y, None, None), lora)
        assert equal(x, before)
        all_, both, plain_ = before.clone(), N(**vars(f)), lambda name, more: T._Matrix.plain(matrix(f, name), 1).double() + sum((o.part(1)[1].double() @ turn(o.part(1)[0]).double()) for o in more)
        all_[a:b] = y

        def by_kind(name):
            """A matrix for every kind, the sound's with both LoRAs."""
            m_, some = matrix(f, name), [l.get(name) for l in (loras[i], mine[i])]
            return N(plain=lambda kind: (T._Matrix.plain(m_, kind).double() + sum(o.part(kind)[1].double() @ turn(o.part(kind)[0]).double() for o in (some if kind == 1 else some[:1]))).float())
        both.qkv, both.proj = by_kind("attention.linear_qkv"), by_kind("attention.linear_proj")
        want = T._attention(both, all_, clip)[a:b]
        got = second.first[0]
        print(f"layer {i}: attention of the second sound against the formula {off(got, want):.3f}, against the clip without its LoRA {off(want, T._attention(N(**{**vars(both), 'qkv': N(plain=lambda kind, q=f.qkv: q.plain(kind)), 'proj': N(plain=lambda kind, q=f.proj: q.plain(kind))}), all_, clip)[a:b]):.2f}")
        assert off(got, want) < .05
        twin = copy.copy(f)
        twin.lora = lora
        if f.moe:
            both.split = by_kind("mlp.split_linear")
        both.ffn = [tuple(by_kind(name) for name in names) for names in ([("mlp.shared_gate_up_proj", "mlp.shared_down_proj"), ("mlp.modality_gate_up_proj", "mlp.modality_down_proj")] if f.moe else [("mlp.gate_up_proj", "mlp.down_proj")])]
        for part, got, want in zip(("feed-forward", "the experts' input"), M.feed_forward(twin, y, second.sizes), T._feed_forward(both, y, second.sizes)):
            if want is not None:
                assert off(got, want) < .05, (i, part, off(got, want))

    # what the clip was given, references, other ways to compute it, several clips
    def given(c):
        """The first latent frame and the first sounds stay as they are, at time 0."""
        v, s = torch.full((c.V,), LEVEL), torch.full((c.A,), LEVEL)
        v[:c.V // c.grid[0]], s[:9] = 0, 0
        return v, s
    for name, more in {"references": dict(refs=refs), "nearby seconds only": dict(near=nearby.Choice(.4, whole=0.)), "two clips": dict(clips=2), "one after the other": dict(clips=2, pieces=parts_of(256)), "references in pieces": dict(refs=refs, pieces=parts_of(128, 256)),
                       "a negative prompt": dict(options=dict(against=(A.Choice(other, prompt, 2.5),))), "a later step": dict(level=.3)}.items():
        plain, _ = run(None, loras, **more)
        twin, _ = run({}, loras, **more)
        new, _ = run(mine, loras, **more)
        assert same(twin, plain) and same(new, plain) and all(off(y[2], y[1]) < (.03 if "nearby" in name else 1e-9) for y in twin) and all(off(y[2], y[1]) > .02 for y in new), (name, [off(y[2], y[1]) for y in twin])
        print(f"{name}: ok")
    assert not same(run(None, loras, options=dict(against=(A.Choice(other, prompt, 2.5),)))[0], run(None, loras)[0])
    for pieces in (None, parts_of(128)):                              # given frames and sounds: every token has a time of its own
        m = model(loras, pieces)
        m.project(prompt)
        out = []
        for own in (None, {}, mine):
            c = M.Clip(m, prompt, *SIZE, 7)
            tv, ta = given(c)
            if own is not None:
                Y.give(c, [(1, own)], (1., 0.))
            out += m.step([c], [(c.video, c.audio, c.audio)[:2 + (own is not None)]], tv, ta, Plan(), loader, lambda: None, schedule_level=LEVEL)
        assert same(out[1:2], out[:1]) and same(out[2:], out[:1]) and equal(out[1][2], out[0][1]) and not equal(out[2][2], out[0][1]), [off(y[2], out[0][1]) for y in out[1:]]
    print("given frames and sounds: ok")

    # LoRAs that start later: each of the two sounds follows its own
    late = when.timed([(1, {}), (3, mine)], (1., .9, .5, 0.))
    c = M.Clip(m, prompt, *SIZE, 7)
    Y.give(c, [(1, {}), (3, mine)], (1., .9, .5, 0.))
    assert c.second.stages == late and c.stages is None
    for level, want in ((1., {}), (.9, {}), (.5, mine)):
        M.turn(c.second, level)
        assert c.second.loras == want, level

    # a LoRA that works on MAGI-2's own sound in the first steps. By hand: the own sound goes in there, and what comes back is added to the second one
    FIRST, levels, then, asks, none = 2, steps.schedule(3), some_lora(32, .02), Y.Own(mine), Y.Own()
    asks.on_own = none.on_own = True

    def of(found, pieces=None):
        m = model(loras, pieces)
        m.project(prompt)
        c = M.Clip(m, prompt, *SIZE, 7)
        Y.give(c, found, levels[0])
        return m, c
    made = lambda found, solver="euler", pieces=None: (lambda m, c: steps.sample(m, loader, Plan(), [c], levels, solver=solver)[0])(*of(found, pieces))

    def by_hand(pieces):
        m, c = of(None, pieces)
        state = [c.video, c.audio, c.audio]
        for i, (now, next_) in enumerate(zip(zip(*levels), list(zip(*levels))[1:])):
            c.second = Y.Second(c, mine if i < FIRST else then)
            v, = m.step([c], [(*state[:2], state[1 if i < FIRST else 2])], *now, Plan(), loader, lambda: None)
            state = [x * (b / a) + (x - y * a) * (1 - b / a) for x, y, a, b in zip(state, v, (*now, now[1]), (*next_, next_[1]))]              # x + (b - a) * y, with the same rounding as in steps.sample()
        return state
    for name, pieces in (("whole", None), ("in pieces", parts_of(128))):
        plain, got, want = made(None, pieces=pieces), made([(1, asks), (FIRST + 1, then)], pieces=pieces), by_hand(pieces)
        assert equal(got[0], plain[0]) and equal(got[1], plain[1]) and all(equal(x, y) for x, y in zip(got, want)), (name, [off(x, y) for x, y in zip(got, want)])
        alone = made([(1, mine), (FIRST + 1, then)], pieces=pieces)[2]
        assert off(got[2], plain[1]) > .01 and off(got[2], alone) > 1e-3, (name, off(got[2], plain[1]), off(got[2], alone))
        print(f"on MAGI-2's own sound, {name}: as by hand, {off(got[2], alone):.3f} from a LoRA that works on the second sound, {off(got[2], plain[1]):.2f} from the own sound")
    real = M.Model.step

    def fed(self, clips, states, level, *more, **words):
        return real(self, clips, [(*state[:2], state[1 if level > levels[0][FIRST] + 1e-6 else 2]) for state in states], level, *more, **words)
    zero, got = made([(1, none)], "uni_pc"), made([(1, asks), (FIRST + 1, then)], "uni_pc")
    M.Model.step = fed
    want = made([(1, mine), (FIRST + 1, then)], "uni_pc")
    M.Model.step = real
    assert equal(zero[2], zero[1]) and equal(zero[0], got[0]) and equal(zero[1], got[1]) and all(equal(x, y) for x, y in zip(got, want))
    c = of([(1, asks)])[1]
    speeds = rand(*c.video.shape), rand(*c.audio.shape), rand(*c.audio.shape)
    for solver in steps.SOLVERS:                                     # velocities that never change: every sampler ends exactly there, if its ideas of the second sound begin from that sound and not from the own one
        end, = steps.sample(N(step=lambda *a, **more: [speeds]), None, None, [c], levels, solver=solver)
        assert all(off(x, start - v) < 1e-5 for x, start, v in zip(end, (c.video, c.audio, c.audio), speeds)), solver
    print("without a LoRA it is the own sound to the last bit. Right with every sampler:", *steps.SOLVERS)

    # the card is full anywhere in the work on the second sound: that part once more, and the same numbers
    want, _ = run(mine, loras, pieces=parts_of(128))
    inside, count, fail, EVERY = [False], [0], set(), 31              # more than one part of the work has

    def within(f):
        def g(*args, **more):
            was, inside[0] = inside[0], True
            try:
                return f(*args, **more)
            finally:
                inside[0] = was
        return g

    def room(f):
        """A kernel that may find no room for its result."""
        def g(*args, **more):
            if inside[0] and not any(more.get(x) is not None for x in ("out", "dst")):
                count[0] += 1
                if count[0] in fail:
                    raise torch.cuda.OutOfMemoryError("made up")
            return f(*args, **more)
        return g
    for name in ("begin", "attention", "forward", "head", "merge"):
        setattr(Y.InPieces, name, within(getattr(Y.InPieces, name)))
    for name in ("quant_in", "quant_blocks", "mm8", "lora_in", "pack", "quantise", "queries8", "keys8", "values16", "attend_part", "gated_up_lora", "route_all"):
        setattr(k, name, room(getattr(k, name)))
    roomy = room(mix)
    k.mix = lambda s, last=None, nxt=None, sizes=None, first=None: (roomy if nxt else mix)(s, last, nxt, sizes, first)
    run(mine, loras, pieces=parts_of(128))
    total = count[0]
    for first in range(1, EVERY + 1):                                 # one of them twice: then streams of the clip go to RAM too
        count[0], fail = 0, {*range(first, total, EVERY), first + 1 + total // (2 * EVERY) * EVERY}
        pieces = parts_of(128)
        got, _ = run(mine, loras, pieces=pieces)
        assert same(got, want) and equal(got[0][2], want[0][2]) and pieces.repeated >= len(fail) * .9, (first, pieces.repeated, len(fail))
    print(f"the card was full at each of {total} places: the same numbers")
print("The second sound: ok")
