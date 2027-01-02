"""In which steps a LoRA works: first_step and last_step of 'MAGI-2 Home Load LoRA'. A step is a noise level, however often a sampler asks the model there.

A LoRA for few steps makes long steps possible. In the first steps of a clip it also softened cuts and weakened actions, so a clip can start without it. Those steps are as long as in a
clip of 16 steps, which the model is made for; the others share the rest, see layout.pace(). As long as the others, they softened the cuts just the same. If such a LoRA works there already,
long steps are right, and another LoRA that starts later changes nothing about them."""
import os

import torch

from .layout import SHIFT, STEPS
from .report import Changed

END, NEAR = 10 ** 9, 5e-6
ROUNDED = .001                                                       # how far a border between two sets of a LoRA may lie beside the noise level of a step


def span(spec):
    """The first and the last step in which this LoRA works."""
    first, last = spec.get("first"), spec.get("last")
    return 1 if first is None else int(first), END if last is None else int(last)


def ranged(specs):
    """Whether one of them leaves out steps."""
    return any(span(s) != (1, END) for s in specs or ())


def _used(specs):
    return [(i, *span(s)) for i, s in enumerate(specs or ()) if float(s["strength"]) and span(s)[0] <= span(s)[1]]


def on_own(spec):
    """Whether this LoRA works on MAGI-2's own sound: one for a second sound whose file asks for that, see second_sound.py."""
    return "on_own" in spec and bool(spec.get("beside"))


def pictured(specs):
    """Those that change the picture. A LoRA for the sound alone, "kinds": (0, its strength), leaves the length of the steps and their bits as they are."""
    return [s for s in specs or () if not s.get("kinds") or float(s["kinds"][0])]


def sets(specs):
    """[(step, numbers of the LoRAs that work from this step on)], beginning with step 1."""
    some, out = _used(specs), []
    for step in sorted({1, *(x for _, a, b in some for x in (a, b + 1) if 1 < x < END)}):
        now = tuple(i for i, a, b in some if a <= step <= b)
        if not out or out[-1][1] != now:
            out.append((step, now))
    return out


def short_steps(specs):
    """How many steps at the start are as long as in a clip of 16 steps: those before the last LoRA starts. Nothing changes if another LoRA ends there and hands over, or if all of
    them have a LoRA for few steps, or this very file, already."""
    from .lora import few_steps
    specs = pictured(specs)
    some = _used(specs)

    def ready(i, a):
        if any(b == a - 1 for j, _, b in some if j != i):
            return True
        fit = [(c, d) for j, c, d in some if j != i and c < a and (_same(specs[i], specs[j], "path") or few_steps(specs[j].get("path"))) and _everywhere(specs[j], specs)]
        return all(any(c <= step <= d for c, d in fit) for step in range(1, a))
    return max((a - 1 for i, a, _ in some if not ready(i, a)), default=0)


def _same(a, b, *names):
    return bool(a.get("path")) and all(a.get(name) == b.get(name) for name in names)


def _everywhere(spec, specs):
    """Whether it works at every noise level of its steps: alone, or with the other sets of its file."""
    left = 1.
    for high, low in sorted((s["noise"] for s in specs if "noise" in s and _same(s, spec, "path", "first", "last")), reverse=True):
        left = min(left, low) if high >= left - ROUNDED else left
    return "noise" not in spec or left <= 0


def length_note(steps, short):
    """What the report says about the length of the steps, or None."""
    if 0 < short < steps < STEPS:
        return f"{'Step 1 is' if short == 1 else f'Steps 1 to {short} are'} as long as in a clip of {STEPS} steps, because a LoRA starts after {'it' if short == 1 else 'them'}. The others share the rest of the clip."


def border(part):
    """The noise level at which this part of the steps is over, on the model's own schedule. The step that begins there already belongs to the rest."""
    return SHIFT * (1 - part) / (1 + (SHIFT - 1) * (1 - part)) + .001


def forgets(clip, level):
    """Whether a step at this noise level sees only noise in the place of a continued clip's memory. The model decides movement and light in the first steps. In the later ones it would copy texture
    from the small pictures, at twice the size: patterns. clip.until: the part of the steps with the memory, as levels of the model's own schedule. A step right at the border is already without."""
    until = getattr(clip, "until", 1.)
    return until < 1 and float(level.max() if torch.is_tensor(level) else level) <= border(until)


def hides(clip, level):
    """Whether a step at this noise level sees only noise in the place of the reference pictures. The first step lays out every frame. With the pictures in sight, it often makes one of them the first
    frame, and the clip begins with a flash. clip.pictures_after: the part of the steps without them, as levels of the model's own schedule. A step right at the border sees them."""
    after = getattr(clip, "pictures_after", 0.)
    return after > 0 and float(level.max() if torch.is_tensor(level) else level) > border(after)


def looks(clip, times):
    """The reference pictures and videos as this step sees them: pure noise in the place of what is hidden. Writes their noise levels into `times`, one per token."""
    forgot, soft, rows = getattr(clip, "forgot", False), getattr(clip, "soft", 0.), clip.refs[0]
    if forgot or soft:
        times[clip.S - clip.past:clip.S] = 1. if forgot else soft
    if forgot:
        rows = clip.blank
    if getattr(clip, "hidden", False):
        rows = torch.cat((clip.dark, rows[clip.pictures:]))
        times[clip.V:clip.V + clip.pictures] = 1.
    return rows


def behind(specs, start):
    """For a sampler that begins at a later step. The node counts the steps of the whole clip, the sampler its own."""
    if not start or not ranged(specs):
        return specs
    return [dict(s, first=max(1, span(s)[0] - start), last=None if s.get("last") is None else int(s["last"]) - start) for s in specs]


def distinct(levels):
    """The different noise levels, from high to low."""
    out = []
    for v in sorted(map(float, levels), reverse=True):
        if not out or out[-1] - v > NEAR:
            out.append(v)
    return out


def level_at(share):
    """The noise level of the video at a share of the way from pure noise, 0, to the finished clip, 1, in the model's own schedule."""
    return SHIFT * (1 - share) / (1 + (SHIFT - 1) * (1 - share))


def _between(own, high, low):
    """The first and the last step that begin between two noise levels."""
    return 1 + sum(v > high + ROUNDED for v in own), sum(v > low + ROUNDED for v in own) if low > 0 else END


def placed(specs, levels, second=True):
    """LoRAs whose part of the clip is given as noise levels, "noise": (from, to), get the steps that begin there. levels: of all steps, and the end. The others stay as they are.
    second: whether this sampler can make a second sound."""
    if not any("noise" in s for s in specs or ()):
        return specs
    own, out = distinct(levels[:-1]), []
    for s in specs:
        if "noise" in s:
            (high, low), (a, b), (most, *whole) = s["noise"], span(s), (END, 1., 0.) if second and on_own(s) else s.get("most", (END, 1., 0.))
            (first, last), (c, d) = _between(own, high, low), _between(own, *whole)
            many = min(d, len(own)) - c + 1 > most                   # in 16 steps, 7 begin where 4 of 8 do
            last = 0 if many else last
            s = {k: v for k, v in s.items() if k not in ("noise", "first", "last")}
            s.update(first=max(a, first), last=None if min(b, last) == END else min(b, last), at=(high, low), none=first > min(last, len(own)), many=many)
        out.append(s)
    return out


def for_passes(specs, sigmas, calls):
    """For a sampler that also asks the model between two steps. sigmas: levels of its steps and the end, calls: of all its passes. Returns the LoRAs with their steps counted in levels of the passes."""
    specs = placed(specs, sigmas, False)
    if not ranged(specs):
        return specs
    own, steps = distinct(calls), len(sigmas) - 1
    before = lambda step: sum(v > float(sigmas[step - 1]) + NEAR for v in own)
    out = []
    for s in specs:
        a, b = span(s)
        out.append(dict(s, first=before(a) + 1 if a <= steps else len(own) + 1, last=None if b >= steps else before(b + 1) if b > 0 else 0, typed=(a, b, steps)))
    return out


def working(specs, levels):
    """For every pass, whether a LoRA works in it. levels: of all passes, and the end."""
    own, some = distinct(levels[:-1]), _used(specs)
    return [any(a <= sum(x >= float(v) - NEAR for x in own) <= b for _, a, b in some) for v in levels[:-1]]


def timed(stages, levels):
    """[(noise level from which on they work, LoRAs)] for a clip with these levels, or None if nothing changes on the way. stages: from lora.stages()."""
    own = distinct(levels[:-1])
    return [(own[step - 1] + 2 * NEAR if step <= len(own) else -1., some) for step, some in stages] if len(stages) > 1 else None


def lines(specs, levels):
    """What the report says about LoRAs that leave out steps, or whose sound or layers have a strength of their own."""
    from .lora import as_one, label, line, strengths
    count, out, specs = len(distinct(levels[:-1])), [], list(specs or ())
    for s in specs:
        first, both = as_one(s, specs), bool(s.get("beside")) and any(strengths(x)[0] and not x.get("beside") and _same(s, x, "path") for x in specs)
        if line(s) and first in (None, s):
            out.append(line({k: v for k, v in s.items() if first is None or k != "set"}, not both))
        (a, b), n, name = span(s), count, label(s)
        if "typed" in s:
            a, b, n = s["typed"]
        if not float(s["strength"]) or a <= 1 and b >= n and not on_own(s):
            continue
        if a <= min(b, n):
            own = ", on MAGI-2's own sound" if on_own(s) else ""
            out.append(f"{name}: " + (f"only step {a}" if a == min(b, n) else f"steps {a} to {min(b, n)}") + f" of {n}{own}.")
        elif s.get("none"):
            rest = any("set" in x and x["path"] == s["path"] and not x.get("none") for x in specs)               # another set of this file works: nothing is missing
            why = "it is made for fewer and longer steps" if s["many"] else f"none of the {n} steps begins between its noise levels {s['at'][0]:.3g} and {s['at'][1]:.3g}"
            out.append((str if rest else Changed)(f"{name}: not used, because {why}."))
        else:
            why = "it ends before this sampler starts" if b < 1 else f"last_step {b} comes before first_step {a}" if b < a else f"it starts at step {a}, and this sampler makes {n}"
            out.append(Changed(f"{name}: not used, because {why}."))
    for i, s in enumerate(specs):
        for x in specs[i + 1:]:
            (a, b), (c, d) = ((y["typed"][:2] if "typed" in y else span(y)) for y in (s, x))
            first, last = max(a, c), min(b, d, s["typed"][2] if "typed" in s else count)
            if first <= last and _same(s, x, "path", "set", "beside") and any(p and q for p, q in zip(strengths(s), strengths(x))):
                out.append(f"{label(s)}: works twice in " + (f"step {first}" if first == last else f"steps {first} to {last}") + ", so its strengths add up there.")
        picture = strengths(s)[0]
        if picture and not s.get("beside") and as_one(s, specs) in (None, s) and any(x.get("beside") and _same(s, x, "path", "set") for x in specs):
            out.append(f"{label(s)}: strength_model {picture:g} changes the picture too. For the sound alone, set it to 0.")
    return out
