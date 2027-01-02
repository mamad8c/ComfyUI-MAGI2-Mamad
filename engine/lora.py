"""LoRAs. They stay beside our INT8 matrices and are never merged: result + strength * alpha / rank * B(A(x)), with the input
before its rounding to 8 bits. Merged, most of a small LoRA would disappear in that rounding.

File: <layer>.lora_A and <layer>.lora_B with layer names such as block.layers.5.attention.linear_qkv, alpha as a tensor or in the metadata
(without it, alpha = rank). Some matrices have one part for video, one for sound and one for text: all of the two first and the two last layers, and mlp.modality_*.

Experts: <layer> = block.layers.5.mlp.moe_mlp.W_gate_up or W_down with one more dimension in front for all 4096 experts of the layer (head * 256 + expert),
or .W_gate_up.1234 for one of them. They wait in RAM, and only the experts that have one cost time.

The sound can have a strength of its own. Text follows the picture. For the experts there is one strength: they don't know which kind of token they get."""
import json
import os
import re
import struct

import torch

from . import kernels as k, lora_sets, when
from .experts import plain
from .files import SafeFile
from .layout import LAYERS
from .settings import changed, not_tested, note

PARTS = {"attention.linear_qkv": 10240, "attention.linear_proj": 6144, "mlp.gate_up_proj": 32768, "mlp.down_proj": 6144, "mlp.shared_gate_up_proj": 4096, "mlp.shared_down_proj": 6144,
         "mlp.modality_gate_up_proj": 4096, "mlp.modality_down_proj": 6144, "mlp.split_linear": 8192, "mlp.merge_linear": 6144}          # the matrices and what each gives
EXPERT_PARTS = {"mlp.moe_mlp.W_gate_up": (4096, 512), "mlp.moe_mlp.W_down": (512, 2048)}
FORMS = ((".lora_A", ".lora_B"), (".lora_A.weight", ".lora_B.weight"), (".lora_A.default.weight", ".lora_B.default.weight"), (".lora_down.weight", ".lora_up.weight"))
PREFIXES = ("diffusion_model.", "base_model.model.", "transformer.", "model.")


def _open(path):
    """The file and its metadata. Reads only the header."""
    name = os.path.basename(path)
    try:
        file = SafeFile(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n)).get("__metadata__") or {}
    except (ValueError, KeyError, OSError, struct.error) as e:
        raise ValueError(f"{name} cannot be read as a safetensors file: {e}. Download it again.") from None
    if not file.complete:
        raise ValueError(f"{name} is incomplete. Download it again.")
    return file, meta


def mine(spec):
    """Whether a tensor belongs to this LoRA: with "set", only those of one set of the file do, see lora_sets.py."""
    return (lambda key: lora_sets.owner(key, spec["prefixes"]) == spec["set"]) if "set" in spec else lambda key: True


def label(spec):
    """How the report calls it."""
    return os.path.basename(str(spec["path"])) + (f" ({spec['set_name']})" if "set" in spec else "")


def _read(spec):
    """{layer: (A, B, alpha / rank)} of one LoRA, on the CPU, and the names of its tensors that are none of these."""
    (file, meta), found, used, own = _open(str(spec["path"])), {}, set(), mine(spec)
    if spec.get("alpha") is not None:
        meta = {**meta, "lora_alpha": spec["alpha"]}
    some = [key for key in file.at if own(key)]
    for key in some:
        for down, up in FORMS:
            layer = key[:-len(down)]
            if key.endswith(down) and layer + up in file.at:
                used |= {key, layer + up, layer + ".alpha"}
                a, b = file.tensor(key).float(), file.tensor(layer + up).float()
                alpha = float(file.tensor(layer + ".alpha").float()) if layer + ".alpha" in file.at else float(meta.get("lora_alpha", a.shape[-2]))
                for prefix in (spec.get("set", ""), *PREFIXES):
                    layer = layer.removeprefix(prefix)
                found[layer] = a, b, alpha / a.shape[-2]
    return found, [key for key in some if key not in used]


def _filled(a, dim):
    """With zeros up to a rank that is a multiple of 32, as the kernels take it."""
    more = list(a.shape)
    more[dim] = -more[dim] % 32
    return torch.cat((a, a.new_zeros(more)), dim).contiguous() if more[dim] else a.contiguous()


class Lora:
    """What one matrix gets added. parts: one (A [rank, in], B [out, rank]) for all tokens, or one each for video, sound and text."""
    def __init__(self, parts):
        self.parts = [(_filled(a, 0), _filled(b, 1)) for a, b in parts]

    def part(self, kind=0):
        return self.parts[kind if len(self.parts) > 1 else 0]

    def slices(self, sizes):
        start = 0
        for kind, n in enumerate(sizes):
            if n:
                yield kind, slice(start, start + n)
            start += n

    def down(self, x, sizes, norm=None):
        """A(x) [T, rank], in 32 bits. norm: the weights of the RMS norm that x still needs."""
        if len(self.parts) == 1 and (norm is None or len(norm) == 1):
            return k.lora_in(x, self.parts[0][0], None if norm is None else norm[0])
        return torch.cat([k.lora_in(x[sl], self.part(kind)[0], None if norm is None else norm[kind if len(norm) > 1 else 0]) for kind, sl in self.slices(sizes)])

    def up(self, h, out, sizes):
        """Adds B(h) to `out`, in place."""
        if len(self.parts) == 1:
            return k.lora_out(h, self.parts[0][1], out)
        for kind, sl in self.slices(sizes):
            k.lora_out(h[sl], self.part(kind)[1], out[sl])
        return out


def _turn(x, r):
    """The orthogonal matrix of the experts file, on every 256 numbers."""
    return (x.unflatten(-1, (-1, 256)) @ r).flatten(-2)


def _act(p):
    g, u = p.chunk(2, -1)
    g = g.clamp(max=7)
    return g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1)


class ExpertLora:
    """The LoRAs of one layer's experts. pairs: {(head, expert): {part: (A, B)}} in RAM."""
    TILES, TILE = 32, 128                                            # tokens of one expert that are multiplied together, and how many such groups at once

    def __init__(self, pairs):
        self.heads = {}
        for (h, e), parts in sorted(pairs.items()):
            self.heads.setdefault(h, []).append((e, parts))
        for h, found in self.heads.items():
            stacks = {}
            for part, (rows, width) in EXPERT_PARTS.items():
                rank = max((len(p[part][0]) for _, p in found if part in p), default=0)
                if rank:
                    a, b = torch.zeros((len(found), rank, width), dtype=torch.bfloat16), torch.zeros((len(found), rows, rank), dtype=torch.bfloat16)
                    for i, (_, p) in enumerate(found):
                        if part in p:
                            a[i, :len(p[part][0])], b[i, :, :len(p[part][0])] = p[part]
                    stacks[part] = a, b
            self.heads[h] = [e for e, _ in found], stacks

    def bytes(self):
        return sum(x.nbytes for _, stacks in self.heads.values() for pair in stacks.values() for x in pair)

    @torch.inference_mode()
    def add(self, bank, x, head, tokens, weights, counts, out, place=None):
        """Adds to out [T, 512] what the LoRAs change in this head: D' act(G' x) - D act(G x), for the calls of the experts that have one. x: the head's input. place: where each expert lies in the bank, see order.py."""
        ids, stacks = self.heads[head]
        ids = [place[e] for e in ids] if place else ids
        counts, d = counts.tolist(), x.device
        starts, places = [0], []
        for n in counts:
            starts.append(starts[-1] + n)
        for i, e in enumerate(ids):
            places += [(i, p, min(self.TILE, starts[e + 1] - p)) for p in range(starts[e], starts[e + 1], self.TILE)]
        if not places:
            return
        r = 1 - 2 * torch.eye(4, device=d).flip(1)
        r = torch.kron(torch.kron(torch.kron(r, r), r), r) / 16
        used = sorted({i for i, _, _ in places})
        at = torch.tensor([ids[i] for i in used], device=d)
        gate, down = plain([m[at] for m in bank])                    # the INT8 weights as decoded for this step
        gate, down = (gate * bank[1][at][..., None]).bfloat16(), (down * bank[3][at][..., None]).bfloat16()
        stacks = {part: [m[used].to(d) for m in pair] for part, pair in stacks.items()}
        up, dn = (stacks.get(part) for part in EXPERT_PARTS)
        total, spot = torch.zeros((len(x), 512), dtype=torch.int64, device=d), {i: n for n, i in enumerate(used)}         # whole numbers: the order of the sums does not matter
        for p in range(0, len(places), self.TILES):
            part = torch.tensor([(spot[i], start, n) for i, start, n in places[p:p + self.TILES]], device=d)
            which, rows = part[:, 0], torch.arange(self.TILE, device=d)[None]
            inside = rows < part[:, 2:]
            rows = (part[:, 1:2] + rows).clamp_(max=len(tokens) - 1)
            tok, w = tokens[rows], weights[rows] * inside
            y = x[tok]
            pre = torch.bmm(_turn(y.float(), r).bfloat16(), gate[which].mT).float()
            hid = _act(pre)
            if up:
                new = _act(pre.baddbmm_(torch.bmm(y.float(), up[0][which].float().mT), up[1][which].float().mT))
                add = torch.bmm(_turn(new - hid, r).bfloat16(), down[which].mT).float()
                hid = new
            else:
                add = torch.zeros((*tok.shape, 512), device=d)
            if dn:
                add.baddbmm_(torch.bmm(hid, dn[0][which].float().mT), dn[1][which].float().mT)
            total.index_add_(0, tok.flatten(), (add * (w[..., None] * 2. ** 24)).round_().long().flatten(0, 1))
        out.copy_(out.float() + (total.double() * 2. ** -24).float())


def _expert(layer, a, b):
    """[(head, expert), A, B] of one entry of the file, None if it is not one of the experts."""
    words = layer.split(".", 3)
    part = next((p for p in EXPERT_PARTS if len(words) == 4 and (words[3] + ".").startswith(p + ".")), None)
    if part is None:
        return None
    rest, (rows, width) = words[3][len(part) + 1:], EXPERT_PARTS[part]
    if not rest and a.ndim == b.ndim == 3 and len(a) == len(b) == 4096:
        found = [(n, a[n], b[n]) for n in b.flatten(1).any(1).nonzero().flatten().tolist()]
    elif rest.isdigit() and int(rest) < 4096 and a.ndim == b.ndim == 2:
        found = [(int(rest), a, b)] if b.any() else []
    else:
        found = None
    if found is None or a.shape[-1] != width or b.shape[-2] != rows or a.shape[-2] != b.shape[-1]:
        raise ValueError(f"{layer} has the shapes {tuple(a.shape)} and {tuple(b.shape)}. An expert takes {width} numbers and gives {rows}. Choose another LoRA.")
    return int(words[2]), part, [(divmod(n, 256), a, b) for n, a, b in found]


def _number(key):
    """The layer that a tensor belongs to, or None."""
    found = re.search(r"\blayers\.(\d+)\.", key)
    return int(found[1]) if found else None


def known_harm(path):
    """The layers that 'auto' leaves out of this file. Seen with Alissonerdx's DMD2 v3: with its layers 0 and 1, clips of 6 steps failed."""
    if not path:
        return ()
    meta = _open(path)[1]                                            # it names itself, also after somebody renamed it
    said = f"{meta.get('method', '')}".startswith("dmd2") and meta.get("version") in ("v3", "v4")
    return (0, 1) if said or re.search(r"dmd2_v[34](?!\d)", os.path.basename(str(path)).lower()) else ()


def few_steps(path):
    """Whether this LoRA is made for few, long steps: DMD2 by its header, or a name that says so."""
    name = os.path.basename(str(path or "")).lower()
    if re.search(r"dmd|ludicrous|turbo|distil|lightning|(?<!\d)\d[-_ ]?steps?(?![a-z]|[-_ ]?\d)", name):   # not 'epoch3_step1200'
        return True
    try:
        return bool(name) and "dmd" in f"{_open(str(path))[1].get('method', '')}".lower()
    except ValueError:                                               # not there: the Run says so
        return False


def layer_shares(text, path=""):
    """What skip_layers says: '0-1, 38:0.5' -> ((0, 1), ((38, 0.5),)), the layers left out and those with a share of the strength. A later word counts more. path: for 'auto'."""
    found = {}
    for word in re.sub(r"\s*:\s*", ":", str(text)).replace(",", " ").split():
        if word.lower() == "auto":
            found.update(dict.fromkeys(known_harm(path), 0.))
            continue
        parts = re.fullmatch(r"(\d+)(?:-(\d+))?(?::(-?(?:\d+\.?\d*|\.\d+)))?", word)
        first, last, share = (int(parts[1]), int(parts[2] or parts[1]), float(parts[3] or 0)) if parts else (1, 0, 0.)
        if first <= last and last >= LAYERS:
            changed(f"skip_layers: {word} goes beyond layer {LAYERS - 1}, the last one. The rest of it counts.")
            last = LAYERS - 1
        elif first > last:
            raise ValueError(f"skip_layers: write layers from 0 to {LAYERS - 1} such as 0,1 or 0-1, with a share of the strength such as 38:0.5, or auto, not '{word}'.")
        found.update(dict.fromkeys(range(first, last + 1), share))
    return tuple(sorted(i for i, share in found.items() if not share)), tuple(sorted((i, share) for i, share in found.items() if share not in (0, 1)))


def sound_number(text):
    """What sound_strength says: a number, or None for the same as strength_model."""
    word = str(text).strip().lower()
    if word in ("", "same"):
        return None
    try:
        value = float(word.replace(",", "."))
    except ValueError:
        value = float("nan")
    if not -100 <= value <= 100:
        raise ValueError(f"sound_strength: write same, or a number from -100 to 100 such as 0.8, not '{text}'.")
    return value


def spec_of(path, strength, sound="same", layers="", **steps):
    """One LoRA as load() takes it. "strength" is what it does to the picture, or to the sound if it leaves the picture alone, so 0 always means: switched off."""
    (skip, shares), own = layer_shares(layers, path), sound_number(sound)
    spec = dict(path=path, strength=strength, skip=skip, **steps)
    if own is not None and own != strength:
        spec.update(strength=strength or own, kinds=(float(strength), own))
    if shares:
        spec["shares"] = shares
    if "auto" in str(layers).lower():
        spec["auto"] = True
    return spec


def specs_of(path, strength, sound="same", layers="", start=0., end=1., **steps):
    """The LoRAs of one file: one, or one for each of its sets. start, end: the part of the clip in which it works, from 0, pure noise, to 1, the finished clip."""
    spec = spec_of(path, strength, sound, layers, **steps)
    high, low = when.level_at(start), when.level_at(end)
    sets = lora_sets.of(_open(path)[1], os.path.basename(str(path)))
    if not sets:
        return [dict(spec, noise=(high, low)) if (high, low) != (1, 0) else spec]
    out = []
    for x in sets:
        one = dict(spec, strength=spec["strength"] * x["strength"], noise=(min(high, x["noise"][0]), max(low, x["noise"][1])), set=x["prefix"], prefixes=tuple(y["prefix"] for y in sets), set_name=x["name"])
        if "kinds" in spec:
            one["kinds"] = tuple(v * x["strength"] for v in spec["kinds"])
        if x["alpha"] is not None:
            one["alpha"] = x["alpha"]
        if x["most"] is not None:
            one["most"] = (x["most"], *x["noise"])                   # counted between the levels of the set itself, wherever the user cuts it
        if x["on_own"] is not None:
            one["on_own"] = x["on_own"] / x["strength"]              # times the strength that it has otherwise, see second_sound.load()
        out.append(one)
    return [x for x in out if x["noise"][0] > x["noise"][1]] or out


def strengths(spec):
    """(for picture and text, for the sound)"""
    return spec.get("kinds") or (float(spec["strength"]),) * 2


def apart(specs):
    """(the LoRAs of the clip, those that only a second sound gets, see second_sound.py)"""
    specs = list(specs or ())
    return [s for s in specs if not s.get("beside")], [s for s in specs if s.get("beside") and float(s["strength"])]


def as_one(spec, specs):
    """The first set of this spec's file, if all sets of it in `specs` have the same strengths: the report and 'Save Clip' then call them one LoRA. None for all others."""
    some = [x for x in specs if "set" in x and float(x["strength"]) and all(x.get(k) == spec.get(k) for k in ("path", "prefixes", "beside"))] if "set" in spec else []
    return some[0] if some and all(strengths(x) == strengths(some[0]) for x in some) else None


def said(specs):
    """The strengths of the LoRAs at work, for the report and for 'Save Clip'."""
    return [s.get("kinds") or float(s["strength"]) for s in specs if s["strength"] and as_one(s, specs) in (None, s)]


def line(spec, alone=True):
    """What the report says about a LoRA whose sound or layers have a strength of their own, or None. alone: nothing else of this file works on the picture."""
    if not float(spec["strength"]) or not any(x in spec for x in ("kinds", "shares", "auto", "usual")):
        return None
    (picture, sound), by = strengths(spec), {}
    for i, share in spec.get("shares", ()):
        by.setdefault(share, set()).add(i)
    skip = set(spec.get("skip", ()))
    some = [f"strength {sound:g} for the sound, beside the picture" + ", which stays as it is without it" * alone if spec.get("beside") else
            f"strength {picture:g} for picture and sound" if picture == sound else f"strength {picture:g} for the picture, {sound:g} for the sound"]
    some += [f"without layers {_ranges(skip)}"] if skip else ["skip_layers auto knows no harmful layers in this file"] if "auto" in spec else []
    some += [f"layers {_ranges(numbers)} at {share:g} times the strength" for share, numbers in sorted(by.items())]
    some += ["taken over from a LoRA node of ComfyUI or another pack"] if "usual" in spec else []
    return f"{label(spec)}: " + "; ".join(some) + "."


def _ranges(numbers):
    """{0, 1, 38} -> '0-1, 38'"""
    starts, ends = [n for n in sorted(numbers) if n - 1 not in numbers], [n for n in sorted(numbers) if n + 1 not in numbers]
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in zip(starts, ends))


def stages(specs, trunk, device, log=lambda line: None):
    """[(step, what load() gives for the LoRAs that work from this step on)], beginning with step 1. One entry if all work in all steps."""
    made, told, out = {}, set(), []
    for step, some in when.sets(specs):
        if some not in made:
            made[some] = load([specs[i] for i in some], trunk, device, log if set(some) - told else lambda line: None)
            told |= set(some)
        out.append((step, made[some]))
    return out


def _together(pairs, part, device):
    """The Lora of one matrix. pairs: [(A [1 or 3, rank, in], B, strength for picture and text, for the sound)], one for every LoRA that changes it."""
    kinds = max(len(a) for a, *_ in pairs)
    make = lambda rows: (torch.cat([a for a, _ in rows]).bfloat16().to(device), torch.cat([b for _, b in rows], 1).bfloat16().to(device))
    if kinds == 1 and any(p != s for *_, p, s in pairs):             # one matrix for all tokens: the sound gets a copy of A or B with its strength
        if part == "attention.linear_qkv":                           # the kernels take one B for all tokens here
            pairs = [(a, b * (p or s), p / (p or s), s / (p or s)) for a, b, p, s in pairs]
            lora = Lora([make([(a[0] * x[i], b[0]) for a, b, *x in pairs]) for i in (0, 1)])
        else:
            lora = Lora([make([(a[0], b[0] * x[i]) for a, b, *x in pairs]) for i in (0, 1)])
        lora.parts.append(lora.parts[0])                             # text
        return lora
    return Lora([make([(a[k % len(a)], b[k % len(b)] * (s if k == 1 else p)) for a, b, p, s in pairs]) for k in range(kinds)])


def load(specs, trunk, device, log=lambda line: None):
    """specs: [{"path", "strength", "skip": layers left out}, ...], see spec_of(). trunk: its SafeFile. Returns {layer number: {part: Lora}} on the card. Several LoRAs become one of a higher rank."""
    sums, routed = {}, {}
    for spec in specs:
        name, strength = label(spec), float(spec["strength"])
        if not strength:
            continue
        fits, others, skip, skipped, wrong = 0, [], set(spec.get("skip", ())), 0, []
        (picture, sound), shares, routes = strengths(spec), dict(spec.get("shares", ())), 0
        layers, unknown = _read(spec)
        unknown = [key for key in unknown if _number(key) not in skip]
        for layer, (a, b, scale) in layers.items():
            if _number(layer) in skip:
                skipped += 1
                continue
            words, scale = layer.split(".", 3), shares.get(_number(layer), 1.) * scale
            try:
                expert = _expert(layer, a, b)
            except ValueError as e:
                wrong.append(str(e))
                continue
            if expert:
                i, part, found = expert
                for key, a, b in found if picture else ():
                    routed.setdefault(i, {}).setdefault(key, {}).setdefault(part, []).append((a, b * (picture * scale)))
                fits, routes = fits + 1, routes + 1
                continue
            if len(words) < 4 or words[3] not in PARTS or layer + ".weight" not in trunk.at:
                others.append(layer)
                continue
            (total, width), rows = trunk.at[layer + ".weight"][1], PARTS[words[3]]
            kinds = total // rows
            if a.ndim == 2 and b.ndim == 2 and kinds > 1 and len(b) == kinds * rows:
                a, b = a.expand(kinds, *a.shape), b.view(kinds, rows, -1)                      # one A for all, one B each
            a, b = a.view(-1, *a.shape[-2:]), b.view(-1, *b.shape[-2:])
            if a.shape[-1] != width or b.shape[-2] != rows or a.shape[-2] != b.shape[-1] or len(a) != len(b) or len(a) not in (1, kinds):
                wrong.append(f"in {layer} its matrices are {tuple(a.shape)} and {tuple(b.shape)}, but the layer takes {width} numbers and gives {rows}.")
                continue
            fits += 1
            if b.any():                                                                     # one of zeros changes nothing
                sums.setdefault((int(words[2]), words[3]), []).append((a, b, picture * scale, sound * scale))
        if routes and picture != sound:
            note(f"{name} also changes experts. They use strength_model for the sound, too: sound_strength works in the other matrices only.")
        if skipped and not fits:
            note(f"skip_layers leaves nothing of {name}, so this LoRA changes nothing.")
            continue
        if wrong and not fits:
            raise ValueError(f"{name} was not made for MAGI-2, choose another LoRA: {wrong[0]}")
        if wrong:
            not_tested(f"{len(wrong)} matrices of {name} have another shape than MAGI-2's layers and are left out: {wrong[0]}")
        if not fits:
            raise ValueError(f"{name} has no LoRA for MAGI-2" + (f": its layers have names like {others[0]}." if others else ".") + " Choose another one.")
        if others or unknown:
            changed(f"{name}: {len(others)} matrices for other layers and {len(unknown)} tensors of other kinds are not used, such as {(others or unknown)[0]}.")
        log(f"{name}: {fits} matrices, strength {picture:g}" + (f", sound {sound:g}" if sound != picture else "") + (f", {skipped} left out in the layers {_ranges(skip)}" if skip else "") + (f". {len(others)} others are NOT used, such as {others[0]}" if others else ""))
    result = {}
    for (i, part), pairs in sums.items():
        result.setdefault(i, {})[part] = _together(pairs, part, device)
    for i, pairs in routed.items():
        result.setdefault(i, {})["experts"] = ExpertLora({key: {part: (torch.cat([a for a, _ in l]).bfloat16(), torch.cat([b for _, b in l], 1).bfloat16()) for part, l in parts.items()}
                                                          for key, parts in pairs.items()})
    return result


def check(path):
    """Raises if this file is not a LoRA for the trunk of MAGI-2."""
    file, _ = _open(path)
    layers = [key.rsplit(".lora_", 1)[0] for key in file.at if ".lora_" in key]
    if not any(layer.endswith(tuple(PARTS)) or ".moe_mlp.W_" in layer for layer in layers):
        raise ValueError(f"{os.path.basename(path)} is not a LoRA for MAGI-2" + (f": its layers have names like {layers[0]}." if layers else ".") + " Choose another one.")


def size_gb(specs, experts=False):
    """GB on the card for the LoRAs of the trunk, or in RAM for those of the experts, before anything is loaded."""
    specs, beside = apart(specs)
    if beside:                                                       # loaded on their own
        return size_gb(specs, experts) + size_gb([dict(s, beside=False) for s in beside], experts)
    held = {some for _, some in when.sets(specs)}                    # each set of LoRAs that work together holds its own copy
    twice = lambda s, key: 1 + ("kinds" in s and not experts and any(ending in key for ending in ((".lora_A", ".lora_down") if ".linear_qkv." in key else (".lora_B", ".lora_up"))))      # the sound's copy
    return sum(size * twice(s, key) * sum(i in some for some in held) for i, s in enumerate(specs) if s["strength"] for key, (_, _, _, size) in SafeFile(s["path"]).at.items()
               if (".moe_mlp.W_" in key) == experts and mine(s)(key) and _number(key) not in s.get("skip", ())) / 1e9
