"""The node 'MAGI-2 Home Time Estimate'. It sits in front of the sampler: model, prompt and latent go through it unchanged. Before the run it follows the wires
to every setting that they carry and to the sampler that gets them; during the run it sees the real things. Without wires it finds the sampler by itself.
engine/estimate.py counts, web/panel.js draws. The page and the run both go through find() and answer(), so they give the same time."""
import asyncio
import functools
import json
import logging
import math
import os
import re
import sys
import threading
import zlib

log = logging.getLogger("MAGI-2 Home")
ME, PASS = "MAGI2HomeTimeEstimate", ("model", "positive", "latent_image")      # PASS: the inputs, and the first outputs in the same order
OURS = {"MAGI2HomeSampler", "MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced", "MAGI2HomeGeneration", "MAGI2HomeGenerationAdvanced"}
ONE, TOGETHER = {"MAGI2HomeGeneration", "MAGI2HomeGenerationAdvanced", "MAGI2HomeGenerationCustom"}, "MAGI2HomeRunTogether"                      # ONE: describes a generation, TOGETHER runs them
MODEL, LOADER, LATENT = "MAGI2HomeForKSampler", "MAGI2HomeLoadModel", ("latent_image", "samples", "latent", "video_latent", "av_latent")
DEFAULT = {"width": 896, "height": 512, "seconds": 5., "fps": 12.5, "steps": 16, "bits": 1.58, "clips": 1}
QUALITY = {"fast": 1.4, "balanced": 1.58, "best": 2.25, "full": 4}
CLIPS = "batch_size", "clips"                                        # clips at once: in the empty latent, and in the older sampler


# ---- the workflow. graph: {id: {"class_type", "inputs", "title"}}, as ComfyUI's API format; a connected input is [id, output]

def _link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[1], bool)


def _source(graph, node, name):
    """The id of the node that is connected to this input, or None. This node itself is only a piece of wire."""
    for _ in range(20):
        value = node["inputs"].get(name)
        if not _link(value) or str(value[0]) not in graph:
            return None
        at, slot = str(value[0]), value[1]
        if graph[at]["class_type"] != ME:
            return at
        if slot >= len(PASS):
            return None
        node, name = graph[at], PASS[slot]
    return None


def _up(graph, start, wanted, first=()):
    """The nearest node on the way up from `start` (included) for which wanted(node) holds. Inputs named in `first` are followed first."""
    ways, seen = [start], set()
    while ways:
        at = ways.pop(0)
        if at is None or at in seen:
            continue
        seen.add(at)
        node = graph[at]
        if wanted(node):
            return at
        names = [n for n, v in node["inputs"].items() if _link(v)]
        ways[:0] = [_source(graph, node, n) for n in names if n in first]
        ways += [_source(graph, node, n) for n in names if n not in first]
    return None


def _value(graph, at, name):
    """(value, id, input) of the place where a setting is written: here, or in a node with a single number that is connected to it. (None, None, None) if only
    a run can tell."""
    for _ in range(20):
        value = graph[at]["inputs"].get(name)
        if not _link(value):
            return value, at, name
        at = _source(graph, graph[at], name)
        single = [n for n, v in graph[at]["inputs"].items() if _link(v) or isinstance(v, (int, float)) and not isinstance(v, bool)] if at else []
        if len(single) != 1:
            break
        name = single[0]
    return None, None, None


def _in_latents(name):
    """Whether this upscaler enlarges without decoding. A network for pictures takes as long as pixels."""
    if not str(name).endswith(".safetensors"):
        return False
    try:
        from .engine.upscale import look
        from .small_node import _file
        return look(_file(name))[0] != "pictures"
    except Exception:                                                                             # the file is not there yet
        return True


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is(name):
    return lambda node: node["class_type"] == name


def _model(graph, at):
    """The node that carries quality and bits: our sampler itself, or 'MAGI-2 Home for KSampler' above another sampler."""
    node = graph[at]
    if node["class_type"] in OURS:
        return at
    if node["class_type"] == ME or not any(_link(node["inputs"].get(name)) for name in LATENT[:3]):
        return None
    return _up(graph, _source(graph, node, "model") or _source(graph, node, "guider"), _is(MODEL), ("model", "guider"))


def _generations(graph, at):
    """The nodes that are connected to 'MAGI-2 Home Run Together', in its order. Empty for another node."""
    if graph[at]["class_type"] != TOGETHER:
        return []
    return [g for g in (_source(graph, graph[at], n) for n in _boxes(graph[at]["inputs"], "generation")) if g]


def _runs(graph, at):
    """Whether this node makes MAGI-2 clips."""
    return bool(_generations(graph, at)) if graph[at]["class_type"] == TOGETHER else graph[at]["class_type"] not in ONE and _model(graph, at) is not None


def _same(value):
    """5.0 as 5: the page cannot tell them apart, a run can."""
    if isinstance(value, dict):
        return {k: _same(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_same(v) for v in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _mark(graph, at):
    """Another number for every change in the nodes that make the text."""
    parts, ways, seen = [], [at], set()
    while ways:
        here = ways.pop()
        if here is None or here in seen or graph[here]["class_type"] in (LOADER, MODEL):
            continue
        seen.add(here)
        parts.append((here, sorted((n, str(_same(v))) for n, v in graph[here]["inputs"].items())))
        ways += [_source(graph, graph[here], n) for n in graph[here]["inputs"]]
    return zlib.crc32(repr(sorted(parts)).encode())


ENCODE, SEVERAL, JOIN = "MAGI2HomeTextEncode", "MAGI2HomeTextEncodeSeveral", "MAGI2HomeJoinTexts"       # give several prompts and their number


def _boxes(given, name):
    """The inputs name_1, name_2 ... in their order, also as "texts.text_1"."""
    numbers = {n: re.search(rf"(?:^|\.){name}_?(\d+)$", n) for n in given}
    return sorted((n for n, m in numbers.items() if m), key=lambda n: int(numbers[n][1]))


def _count(graph, at):
    """How many prompts this node gives, or None if it isn't one of those that count them."""
    given = graph[at]["inputs"] if at else {}
    if at and graph[at]["class_type"] == JOIN:
        return sum(_count(graph, _source(graph, graph[at], n)) or 1 for n in _boxes(given, "text") if _link(given[n])) or None
    return int(_number(given.get("prompts")) or 0) or None if at and graph[at]["class_type"] == SEVERAL else None


def _encoders(graph, at):
    """The nodes that read the text encoder's file for this prompt. 'Several Prompts' reads it once for all its boxes."""
    if at is None:
        return set()
    if graph[at]["class_type"] == JOIN:
        given = graph[at]["inputs"]
        return {e for n in _boxes(given, "text") if _link(given[n]) for e in _encoders(graph, _source(graph, graph[at], n))}
    return {at}


def _texts(graph, at):
    """The words of all prompts that this node gives. None in the place of one that only a run can tell."""
    kind = graph[at]["class_type"] if at else None
    given = graph[at]["inputs"] if at else {}
    if kind == JOIN:
        return [t for n in _boxes(given, "text") if _link(given[n]) for t in _texts(graph, _source(graph, graph[at], n))]
    if kind == SEVERAL:
        return [given[n] if isinstance(given[n], str) else _text(graph, _source(graph, graph[at], n)) for n in _boxes(given, "prompt")]
    return [_text(graph, at)]


def _text(graph, at):
    """The words of the one prompt that this node encodes, or None if only a run can tell."""
    for _ in range(20):
        if at is None:
            return None
        given = graph[at]["inputs"]
        texts = [v for n, v in given.items() if n in ("prompt", "text", "value", "string") and isinstance(v, str)]
        if len(texts) == 1:
            return texts[0]
        ways = [_source(graph, graph[at], n) for n in ("prompt", "text", "conditioning", "positive") if _link(given.get(n))]
        at = ways[0] if len(ways) == 1 else None
    return None


FULL = 1024, 1024                                                    # a picture whose size only the run knows is counted like this: 4,096 tokens
HOP = 44100 / 1024                                                   # sound tokens per second


@functools.lru_cache(maxsize=256)
def _header(path, *stamp):
    """(width, height, frames, frames per second, seconds of sound) from the header of a picture, video or sound. None for what it does not have. stamp: another one for a changed file."""
    from PIL import Image
    try:
        with Image.open(path) as f:
            return f.width, f.height, 1, None, None
    except OSError:
        import av                                                    # comes with ComfyUI
    with av.open(path) as f:
        video, sound = (next(iter(x), None) for x in (f.streams.video, f.streams.audio))
        length = lambda x: float(x.duration * x.time_base) if x.duration else f.duration / 1e6
        fps = float(video.average_rate) if video else None
        return (*((video.width, video.height, video.frames or round(length(video) * fps), fps) if video else (None,) * 4), length(sound) if sound else None)


def _media(graph, at, name):
    """_header() of the file that this node loads, or None if it cannot be read before the run. Only files in ComfyUI's own folders."""
    try:
        import folder_paths
        path = os.path.abspath(folder_paths.get_annotated_filepath(_value(graph, at, name)[0]))
        if not any(os.path.commonpath((path, home)) == home for home in map(os.path.abspath, (folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory()))):
            return None
        info = os.stat(path)
        return _header(path, info.st_mtime_ns, info.st_size)
    except Exception:
        return None


def _camera(graph, at, latent=False):
    """The same of the rough video that 'MAGI-2 Home Camera Move' will make, or None if the size of its picture is not known yet. latent: of the clip that begins with it."""
    from .engine.camera import most_for, size_for
    source = _source(graph, graph[at], "picture")
    film = _media(graph, source, "file") if source and graph[source]["class_type"] == "LoadVideo" else None
    seen = [film[:2]] if film and film[0] else _pictures(graph, graph[at], "picture")[0]
    seconds, fps, width, height = (_number(_value(graph, at, n)[0]) for n in ("seconds", "fps", "width", "height"))
    if not seen or not seen[0] or not seconds:
        return None
    if film and film[2] and film[3]:
        seconds = min(seconds, film[2] / film[3])
    fps, width, height = fps or 12.5, int(width or 0), int(height or 0)
    return *size_for(*seen[0], width, height, most_for(bool(film), latent, width, height)), max(1, round(seconds * fps)), fps, None


FINISHED = {"MAGI2HomeImprove", "MAGI2HomeChangeShape", "MAGI2HomeContinue", "MAGI2HomeChangeSeconds", "MAGI2HomeBridge"}       # begin with a finished clip and take its size


def _finished(graph, at):
    """engine/finished.py made() for such a node, or {} if something of it is known only during the run."""
    if at is None or graph[at]["class_type"] not in FINISHED:
        return {}

    def film(name):
        source = _source(graph, graph[at], name)
        found = _media(graph, source, "file") if source and graph[source]["class_type"] == "LoadVideo" else None
        return found if found and all(found[:4]) else None

    def value(name, default):
        if name not in graph[at]["inputs"]:
            return default
        x = _value(graph, at, name)[0]
        if x is None:
            raise LookupError(name)
        return x if isinstance(default, str) else float(x)

    try:
        from .engine.finished import made
        clip, after = film("video"), film("next_video")
        return made(graph[at]["class_type"], clip, after, value) if clip and (after or not _link(graph[at]["inputs"].get("next_video"))) else {}
    except Exception as e:
        log.debug("Time estimate: the clip of %s is not known: %s", graph[at]["class_type"], e)
        return {}


def _pictures(graph, node, name="image"):
    """([(width, height) of every picture that comes through this input, None for a size that only a run can tell], whether their number is certain). Nodes with one wire are taken
    to keep the number, but not the size."""
    at = _source(graph, node, name)
    if at is None:
        return [None] * _link(node["inputs"].get(name)), False
    node = graph[at]
    kind, wires = node["class_type"], sorted((n for n, v in node["inputs"].items() if _link(v)), key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)])
    if kind == "LoadImage":
        seen = _media(graph, at, "image")
        return [seen and seen[0] and seen[:2] or None], True
    if kind in ("ImageBatch", "BatchImagesNode", "BatchImagesMasksLatentsNode"):
        found = [_pictures(graph, node, n) for n in wires]
        sizes = [size for some, _ in found for size in some]
        return sizes[:1] * len(sizes), all(sure for _, sure in found)                       # ComfyUI gives them all the size of the first
    if kind == "ImageFromBatch":
        length = _number(_value(graph, at, "length")[0])
        return _pictures(graph, node, "image")[0][:1] * int(length or 1), length is not None
    if "image" not in wires and len(wires) != 1:
        return [None], False
    sizes, sure = _pictures(graph, node, "image" if "image" in wires else wires[0])
    if kind == "RepeatImageBatch":
        amount = _number(_value(graph, at, "amount")[0])
        return sizes * int(amount or 1), sure and amount is not None
    size = tuple(int(_number(_value(graph, at, n)[0]) or 0) for n in ("width", "height")) if kind == "ImageScale" else (0, 0)
    return [size if min(size) > 0 else None] * len(sizes), sure


def _one_each(graph):
    """The graph with a chain of 'MAGI-2 Home Reference' in the place of every 'MAGI-2 Home References', one for each of its inputs."""
    from .engine.references import KINDS
    graph, out = dict(graph), dict(graph)
    for at, node in list(graph.items()):
        if node["class_type"] != "MAGI2HomeReferences":
            continue
        given = node["inputs"]
        settings, last = {n: given.get(n) for n in ("too_long", "video_sound", "detail", "leave_out")}, given.get("references")
        if isinstance(given.get("files"), str) and given["files"].strip():                   # as if each came from its own node
            from .engine import media_files as F
            given, first = dict(given), F.number({n: v for n, v in given.items() if n.startswith("refs.") and _link(v)})
            node = {**node, "inputs": given}
            for i, path in enumerate(F.lines(given["files"]), first):
                kind, me = F.kind(path) or "image", f"{at} file {i}"
                graph[me] = out[me] = {"class_type": f"Load{kind.capitalize()}", "inputs": {"file" if kind == "video" else kind: path}}
                given[f"refs.ref_{i}"] = [me, 0]
        names = sorted((n for n, v in given.items() if n.startswith("refs.") and _link(v)), key=lambda n: int(n.rsplit("_", 1)[1]))
        for i, name in enumerate(names):
            source = _source(graph, node, name)
            kind = _kind(graph[source]["class_type"], given[name][1]) if source else "image"
            if kind == "image" and given.get("several_pictures") != KINDS[1] and len(_pictures(graph, node, name)[0]) > 1:
                kind = "video"                                                              # its frames
            me = at if i == len(names) - 1 else f"{at} {name}"
            out[me], last = {"class_type": "MAGI2HomeReference", "inputs": {**settings, kind: given[name], "references": last}}, [me, 0]
    return out


def _kind(node, slot):
    """What comes out of this node: "image", "video" or "audio"."""
    try:
        import nodes
        kind = str(nodes.NODE_CLASS_MAPPINGS[node].RETURN_TYPES[slot]).lower()
    except Exception:
        kind = {"LoadVideo": "video", "LoadAudio": "audio"}.get(node)
    return kind if kind in ("video", "audio") else "image"


def _references(graph, at):
    """What the references above this node are, as far as it is known before a run: "tokens" for the model, "text" tokens for the text encoder with every prompt, "mp" millions of pixels to
    read, "gb" of RAM that they stay in; "pictures" and "unsized", how many and how many of them without a size; "videos", "sounds"; "unread", videos and sounds that are not counted;
    "sure", whether the number of pictures is certain."""
    from .engine import references as R
    from .engine.text import IMAGE, VIDEO, _size
    f = dict(tokens=0, text=0, mp=0., gb=0., pictures=0, unsized=0, videos=0, sounds=0, unread=0, sure=True)
    graph = _one_each(graph)
    ways, seen, given = [at], set(), {"image_scale": 1., "video_scale": 1., "longest_side": 0, "video_fps": R.FPS}
    encoder = _up(graph, at, lambda n: "image_scale" in n["inputs"], ("references", "ref_latents"))
    given.update({n: v for n in given for v in [encoder and _number(_value(graph, encoder, n)[0])] if v})
    longest = given["longest_side"]

    def used(at):
        """The share of the tokens of its pictures and videos that this node keeps, if enough of them look alike."""
        if at is None:
            return 1.
        share = _number(_value(graph, at, "leave_out")[0])
        return 1 - R.share(_value(graph, at, "detail")[0], R.LEAVE_OUT if share is None else share)

    def hear(seconds, cut):
        f["tokens"] += math.ceil(min(seconds, R.LONGEST if cut else R.most_seconds(seconds)) * HOP)

    def watch(video, cut, part):
        w, h, count, fps, _ = video
        count = min(count, math.floor(R.LONGEST * fps)) if cut else count
        W, H = R.shrink(*R.video_size(w, h), given["video_scale"], longest)
        n = len(R.frames_at(count, fps, given["video_fps"]))
        f["tokens"] += max(1, round((math.ceil((n - 1) / 4) + 1) * (W // 16) * (H // 16) * part))
        n = len(R.frames_at(count, fps, 2.))                                                # the text encoder sees two frames per second, and makes one of them
        W, H = _size(max(2, n), w, h, *VIDEO)
        f["text"] += math.ceil(n / 2) * (W * H // 1024 + 12)
        f["mp"], f["gb"] = f["mp"] + count * w * h / 1e6, f["gb"] + count * w * h * 3 / 1e9

    while ways:
        here = ways.pop()
        if here is None or here in seen:
            continue
        seen.add(here)
        node = graph[here]
        if node["class_type"] == "MAGI2HomeTalk" and node["inputs"].get("recording") != "only use its voice":
            continue                                                 # the recording is the clip's own sound
        cut, own = node["inputs"].get("too_long") == "cut", node["inputs"].get("video_sound") is not False
        part = min(used(here), used(encoder))
        if _link(node["inputs"].get("image")):
            sizes, sure = _pictures(graph, node)
            f["sure"] &= sure
            for size in sizes:
                w, h = size or FULL
                W, H = R.shrink(*min(R.SIZES, key=lambda s: abs(math.log(w / h) - math.log(s[0] / s[1]))), given["image_scale"], longest)
                looks = _size(1, w, h, *IMAGE)
                f["tokens"] += max(1, round((W // 16) * (H // 16) * part))
                f["text"] += looks[0] * looks[1] // 1024 + 12
                f["mp"], f["gb"] = f["mp"] + w * h / 1e6, f["gb"] + w * h * 15 / 1e9         # twelve bytes per pixel as ComfyUI keeps it, three in the bundle
                f["pictures"], f["unsized"] = f["pictures"] + 1, f["unsized"] + (size is None)
        video, sound = (_source(graph, node, n) if _link(node["inputs"].get(n)) else None for n in ("video", "audio"))
        if _link(node["inputs"].get("video")):
            f["videos"] += 1
            film = _media(graph, video, "file") if video and graph[video]["class_type"] == "LoadVideo" else _camera(graph, video) if video and graph[video]["class_type"] == "MAGI2HomeCameraMove" else None
            if film and film[0]:
                try:
                    watch(film, cut, part)
                except R.BadReference:                                                      # too small: the run says so
                    f["unread"] += 1
                if film[4] and own and not _link(node["inputs"].get("audio")):
                    hear(film[4], cut)
            else:
                f["unread"] += 1
        if _link(node["inputs"].get("audio")):
            f["sounds"] += 1
            heard = _media(graph, sound, "audio") if sound and graph[sound]["class_type"] == "LoadAudio" else None
            if heard and heard[4]:
                hear(heard[4], cut)
            else:
                f["unread"] += 1
        ways += [_source(graph, node, n) for n in ("references", "ref_latents")]
    return f


def _hint(model, text):
    """What the box says about references that are not counted exactly, or None. model, text: _references() of what the sampler and the text node get."""
    n, all_, out = model["unsized"], model["pictures"], []
    if n:
        out.append((f"{n} reference picture{'s, sizes' if n > 1 else ', size'} not known yet: " if n == all_ else f"{n} of {all_} reference pictures, size{'s' if n > 1 else ''} not known yet: ")
                   + f"counted as {FULL[0]} × {FULL[1]}{' each' if n > 1 else ''}.")
    if model["unread"]:
        out.append("Not counted: " + (f"{model['unread']} reference videos or sounds" if model["unread"] > 1 else "a reference video" if not model["sounds"] else "a reference sound" if not model["videos"] else "a reference video or sound")
                   + f", because {'their' if model['unread'] > 1 else 'its'} length is not known yet.")
    if any(text[k] for k in ("pictures", "videos", "sounds")) and not any(model[k] for k in ("pictures", "videos", "sounds")):
        out.append("The references are connected only to the text node. Connect ref_latents to the sampler too, or the video model does not get them.")
    return " ".join(out) or None


def _behind(graph, node, me):
    return me is not None and any(_link(v) and str(v[0]) == me for v in node["inputs"].values())


def _fed(graph, me):
    """The samplers that get something from this node, over the wires that leave it."""
    users = {}
    for at, node in graph.items():
        for value in node["inputs"].values():
            if _link(value):
                users.setdefault((str(value[0]), None if str(value[0]) != me else value[1]), []).append(at)
    ways, seen, found = [at for slot in range(len(PASS)) for at in users.get((me, slot), ())], set(), []
    while ways:
        at = ways.pop(0)
        if at in seen:
            continue
        seen.add(at)
        if _runs(graph, at):
            found.append(at)
        else:
            ways += users.get((at, None), ())
    return found


def _above(graph, at):
    ways, seen = [at], set()
    while ways:
        here = ways.pop()
        if here is not None and here not in seen:
            seen.add(here)
            ways += [_source(graph, graph[here], n) for n in graph[here]["inputs"]]
    return seen


def find(graph, asked=None, me=None):
    """What the workflow asks for: _one() of the sampler, with "samplers": [{id, name}], "sampler": id or None, and "generations": _one() of each if several with
    their own settings run together. asked: the id of the sampler that the user chose. me: the id of this node. What is plugged into it counts; the rest
    comes from the sampler it feeds, or else from the one that uses the same model, prompt and latent, or else from any."""
    graph = {str(k): {"class_type": str(n.get("class_type")), "inputs": n.get("inputs") or {}, "title": n.get("title") or (n.get("_meta") or {}).get("title")}
             for k, n in graph.items() if isinstance(n, dict)}
    from .preset_node import plain
    graph = plain(graph)
    me = str(me) if str(me) in graph else None
    wires = {name: _source(graph, graph[me], name) for name in PASS} if me else dict.fromkeys(PASS)
    ids = _fed(graph, me) if me else []
    if not ids:
        ids = [at for at in graph if _runs(graph, at)]
        plugged = {at for at in wires.values() if at}
        if plugged and ids:
            shared = {at: len(plugged & _above(graph, at)) for at in ids}
            ids = [at for at in ids if shared[at] == max(shared.values())]
    at = str(asked) if str(asked) in ids else ids[0] if ids else None
    several = [{**_one(graph, g, dict.fromkeys(PASS), me), "id": g, "title": graph[g]["title"]} for g in _generations(graph, at)] if at else []
    together = _number(_value(graph, at, "at_once")[0]) if several else None
    return {**(several[0] if several else _one(graph, at, wires, me)), "generations": several, "sampler": at,
            "at_once": int(together) if together and together.is_integer() else 0,
            "samplers": [{"id": n, "name": graph[n]["title"] or graph[n]["class_type"]} for n in ids]}


def _one(graph, at, wires, me):
    """The settings of one sampler: {"clip": {key: {value, from, node, input}}, "request": more for the formula, "pc": {ram_gb, ssd_gb_s}, "files",
    "also": [what else counts], "references": what the box says about them or None, "quality_at", "bits_at", "text": changes with the prompt, "prompts": [its words or None],
    "latent": "" if the size is read from one, "none" without one, "unread" if it is known only during the run}. at: its id, or None if there are only wires."""
    clip, more, also = {k: {"value": v, "from": ""} for k, v in DEFAULT.items()}, {"quality": "balanced"}, []
    result = {"clip": clip, "request": more, "pc": {}, "files": None, "text": None, "prompts": [None], "latent": "", "also": also, "references": None, "loader_at": None, "quality_at": (None, None), "bits_at": (None, None), "encoders": []}
    node = graph[at] if at else {"class_type": None, "inputs": {}}
    latent = wires["latent_image"] or next(filter(None, (_source(graph, node, n) for n in LATENT)), None)
    result["latent_key"] = _mark(graph, latent)
    above = [wires["model"], _source(graph, node, "model"), _source(graph, node, "guider")]
    model = at if node["class_type"] in OURS else _up(graph, next(filter(None, above), None), _is(MODEL), ("model", "guider"))
    loader = _up(graph, wires["model"] or (_source(graph, graph[model], "model") if model else None), _is(LOADER), ("model",))

    def take(key, where, given):
        """A number from the workflow. What another node computes only during the run keeps its default, and says so. So does a width of 0: Continue Clip takes the size of its video."""
        if where is None or given not in graph[where]["inputs"]:
            return False
        value, place, slot = _value(graph, where, given)
        value = _number(value)
        clip[key] = {"value": DEFAULT[key], "from": "assumed"} if value is None or key in ("width", "height") and not value else {"value": int(value) if value == int(value) else value, "from": "", "node": place, "input": slot}
        return True

    # size, length and clips at once: in the sampler itself, or in the latent above it
    sized = lambda n: "width" in n["inputs"] and "height" in n["inputs"]
    source = at if at and sized(node) else _up(graph, latent, sized, LATENT)
    for key in ("width", "height", "fps"):
        take(key, source, key)
    if not take("seconds", source, "seconds") and source and "length" in graph[source]["inputs"]:      # a latent for Wan 2.2 counts frames
        frames = _number(_value(graph, source, "length")[0])
        clip["seconds"] = {"value": round(max(1., frames - 2) / clip["fps"]["value"], 2), "from": f"{frames:.0f} frames"} if frames else {"value": DEFAULT["seconds"], "from": "assumed"}
        if frames:
            more["latent_frames"] = int((frames - 1) // 4) + 1
    exact = 0
    if source and graph[source]["class_type"] == "MAGI2HomeEmptyLatent" and graph[source]["inputs"].get("frames"):      # counts instead of seconds
        exact = _number(_value(graph, source, "frames")[0])
        if exact:
            clip["seconds"] = {"value": round(exact / clip["fps"]["value"], 4) if exact > 1 else 0, "from": f"{exact:.0f} frame{'s' * (exact > 1)}"}
        elif exact is None:                                          # known only during the run
            clip["seconds"] = {"value": DEFAULT["seconds"], "from": "assumed"}
    film = _camera(graph, source, True) if source and graph[source]["class_type"] == "MAGI2HomeCameraMove" else None
    if film:                                                         # the clip has the size of its picture
        clip.update(width={"value": film[0], "from": ""}, height={"value": film[1], "from": ""}, seconds={"value": round(film[2] / film[3], 2), "from": ""})
    old = _finished(graph, source)
    if old:                                                          # the size, and mostly the length, of a finished clip
        from .engine.layout import STILL
        clip.update({k: {"value": old[k], "from": ""} for k in ("width", "height", "fps")})
        more["latent_frames"] = old["frames"]
        if "seconds" not in graph[source]["inputs"]:
            clip["seconds"] = {"value": round(max(0, old["frames"] * 4 - 3 - STILL) / old["fps"], 2), "from": ""}
        more.update({k: old[k] for k in ("past", "until", "read") if old[k]})
        if old["strength"] < 1:
            more["strength"] = old["strength"]
            also.append(f"strength {old['strength']:g}")
    result["latent"] = "" if source else "unread" if latent else "none"
    if result["latent"]:
        for key in ("width", "height", "seconds", "fps"):
            clip[key]["from"] = "assumed"
    counted = next(filter(None, (_count(graph, _source(graph, graph[source], n)) for n in CLIPS)), None) if source else None
    if counted:
        clip["clips"] = {"value": counted, "from": "one per prompt"}
    else:
        any(take("clips", source, n) for n in CLIPS)
    given = graph[source]["inputs"] if source else {}
    for key, names in (("first_frame", ("first_frame", "start_image")), ("last_frame", ("last_frame", "end_image"))):
        if any(_link(given.get(n)) for n in names):
            more[key] = True
            also.append(key.replace("_", " "))
    if exact:
        from .engine.layout import exact_frames
        more["latent_frames"] = exact_frames(int(exact), float(clip["fps"]["value"]), more.get("first_frame"), more.get("last_frame"))[0]

    # the steps, as written. The formula cuts them like the sampler
    of = lambda where, name: _value(graph, where, name) if where else (None, None, None)
    take("steps", at, "steps")
    plan, levels = at, _source(graph, node, "sigmas")
    if levels:
        plan = _up(graph, levels, lambda n: "steps" in n["inputs"] or isinstance(n["inputs"].get("sigmas"), str))
        if plan and "steps" in graph[plan]["inputs"]:
            take("steps", plan, "steps")
        else:
            numbers = [float(x) for x in re.findall(r"\d+\.?\d*|\.\d+", graph[plan]["inputs"]["sigmas"])] if plan else []
            clip["steps"] = {"value": max(1, len(numbers) - 1) if numbers else DEFAULT["steps"], "from": "from sigmas" if numbers else "assumed"}
            if len(numbers) > 1:
                more["sigmas"] = numbers
    scheduler = of(plan, "scheduler")[0]
    if isinstance(scheduler, str):
        more["scheduler"] = scheduler
    if levels and (levels != plan or not plan or graph[plan]["class_type"] not in ("ManualSigmas", "BasicScheduler")):
        more["provisional"] = True
    if levels and "sigmas" not in more and not scheduler:
        more["provisional"] = True
    for name in ("video_shift", "audio_shift"):
        value = _number(of(model, name)[0])
        if value is not None:
            more[name] = value
    if of(at, "add_noise")[0] in ("disable", False):
        more["add_noise"] = False
    denoise, first, last = (_number(of(where, n)[0]) for where, n in ((plan, "denoise"), (at, "start_at_step"), (at, "end_at_step")))
    if denoise is not None and denoise != 1:
        more["denoise"] = denoise
        also.append(f"denoise {denoise:g}")
    steps = clip["steps"]["value"]
    if first or last is not None and last < steps:
        more.update(start_at_step=int(first or 0), end_at_step=int(steps if last is None else last), leftover_noise=of(at, "return_with_leftover_noise")[0] in (True, "enable"))
        also.append(f"only steps {int(first or 0) + 1} to {int(min(steps, steps if last is None else last))}")
    chosen = _up(graph, _source(graph, node, "sampler"), lambda n: "sampler_name" in n["inputs"])
    kind = of(chosen or at, "sampler_name")[0]
    if _link(node["inputs"].get("sampler")) and not chosen or _link(node["inputs"].get("sampler_name")) and not kind:
        more["provisional"] = True
    if isinstance(kind, str) and kind != "euler":
        more["sampler"] = kind
        also.append(kind)
    guide = at if "cfg" in node["inputs"] else _up(graph, _source(graph, node, "guider"), lambda n: "cfg" in n["inputs"])
    cfg = _number(of(guide, "cfg")[0])
    words_of = lambda n: _text(graph, n) if n else None
    negative = _source(graph, node, "negative") or (_source(graph, graph[guide], "negative") if guide else None)
    if cfg is not None and cfg != 1 and not negative and node["class_type"] in OURS:
        also.append("cfg 1 without a negative prompt")
    elif cfg is not None and cfg != 1:
        positive = _source(graph, node, "positive") or (_source(graph, graph[guide], "positive") if guide else None)
        more.update(cfg=cfg, same_negative=words_of(negative) is not None and words_of(negative) == words_of(positive))
        also.append(f"cfg {cfg:g}" + ("" if more["same_negative"] else ", which computes every step twice"))

    # bits
    quality, bits = (of(model, n) for n in ("quality", "bits"))
    result["quality_at"], result["bits_at"] = quality[1:] if quality[0] is not None else (None, None), bits[1:] if bits[0] is not None else (None, None)
    if quality[0] in QUALITY:
        more["quality"] = quality[0]
    text = str(bits[0] if bits[0] is not None else "auto").strip() or "auto"
    clip["bits"] = {"value": QUALITY[more["quality"]], "from": more["quality"]} if text == "auto" else {"value": text, "from": ""}
    more["bits"] = None if text == "auto" else text

    # what lies between the files and the sampler
    from .engine.when import level_at, short_steps
    loras, late, count, seen, ways = [], [], 0, set(), above + ([_source(graph, graph[model], "model")] if model else [])
    attention_seen = False
    while ways:
        here = ways.pop()
        if here is None or here in seen or graph[here]["class_type"] in (LOADER, MODEL):
            continue
        seen.add(here)
        kind, given = graph[here]["class_type"].lower(), graph[here]["inputs"]
        if "lora" in kind:
            if kind in ("magi2homeloadlora", "magi2homeloadloramodel"):
                from .engine.lora import spec_of
                picture = _number(of(here, "strength_model")[0])
                sound = of(here, "sound_strength")[0] if given.get("sound_strength") is not None else "same"
                kinds = None
                # Count a possible LoRA when the graph cannot tell whether it is on.
                if picture is None or sound is None:
                    more["provisional"] = True
                    strength = 1.
                else:
                    try:
                        one = spec_of("", picture, sound)
                        strength, kinds = one["strength"], one.get("kinds")
                    except ValueError:
                        more["provisional"] = True
                        strength = picture
            else:
                strength, kinds = next((x for x in (_number(of(here, n)[0]) for n in given if n.startswith("strength")) if x is not None), 1.), None
            if strength:
                name = of(here, "lora_name")[0] or next((v for v in given.values() if isinstance(v, str) and v.endswith(".safetensors")), None)
                count += 1
                spec = dict(path=_lora_path(name) or name or "", strength=strength, skip_layers=of(here, "skip_layers")[0] or "", **({"kinds": kinds} if kinds else {}))
                for key, slot, default in (("first", "first_step", 1), ("last", "last_step", 10000)):
                    value = _number(of(here, slot)[0])
                    if value is not None and value != default:
                        spec[key] = int(value)
                    elif value is None and slot in given:
                        more["provisional"] = True
                for slot in ("start_percent", "end_percent"):
                    value = _number(of(here, slot)[0])
                    if value is not None:
                        spec[slot] = min(1., max(0., value))
                    elif slot in given:
                        more["provisional"] = True
                part = spec.get("start_percent", 0.), spec.get("end_percent", 1.)
                if part != (0., 1.):                                 # not at every noise level of its steps
                    spec["noise"] = tuple(map(level_at, part))
                some = [spec]
                if of(here, "sound_when")[0] == "beside the picture":                            # what it does to the picture, and what a second sound gets: engine/second_sound.py
                    picture, sound = kinds or (strength, strength)
                    some = [{**spec, "strength": x, "kinds": both, **own} for x, both, own in ((picture, (picture, 0.), {}), (sound, (0., sound), {"beside": True})) if x]
                loras += [(name, x["strength"]) for x in some]
                late += some
        if "attention" in kind and not attention_seen:
            attention_seen = True  # full explicitly clears any upstream choice
            method = str(of(here, "method")[0]).partition(" 0")[0]                                # "mamad 0.6" is as fast as "mamad" for the estimate, or faster
            from .engine.layout import BEST
            if method in BEST:
                more["attention"] = {k: of(here, k)[0] for k in given if k not in ("model", "nearby_seconds")}
                also.append(f"{method} attention")
            elif method != "full":
                more["provisional"] = True
            near = _number(of(here, "nearby_seconds")[0]) if given.get("nearby_seconds") is not None else 0
            if near is None:
                more["provisional"] = True
            elif near:
                more["nearby"] = float(near)
                also.append("nearby seconds")
        if kind == "magi2homeshortcuts" and "shortcuts" not in more:                              # the one next to the sampler counts, also if it is off
            more["shortcuts"] = {k: of(here, k)[0] for k in given if k != "model" and of(here, k)[0] is not None}
            if more["shortcuts"].get("shortcut", "off") != "off":
                also.append(f"{more['shortcuts']['shortcut']} shortcuts")
        if "smallsteps" in kind:                                                                  # all of them count, see engine/small.py
            few, scale = (_number(of(here, n)[0]) for n in ("small_steps", "scale"))
            few = min(int(4 if few is None else few), steps - 1)
            scale = .75 if scale is None else scale
            if few > 0 and scale < 1:
                more["small"] = [*(more.get("small") or ()), (few, scale, _in_latents(of(here, "upscaler")[0]))]
                also.append(f"{few} small step{'s' if few > 1 else ''}")
        ways.append(_source(graph, graph[here], "model"))
    if loras:
        more["loras"], more["lora_specs"], more["short"] = loras[::-1], late[::-1], short_steps(late)
        also.append("1 LoRA" if count == 1 else f"{count} LoRAs")
    more["read_ahead"] = "auto" if node["class_type"] in OURS and not (_behind(graph, node, me) and wires["positive"]) else "off"       # it reads ahead only if the prompt can wait
    result["loader_at"] = loader
    if loader:
        given = graph[loader]["inputs"]
        result["pc"] = {name: _number(_value(graph, loader, name)[0]) or None for name in ("ram_gb", "ssd_gb_s", "max_ram_gb")}                 # 0: read from this PC
        if more["read_ahead"] == "auto" and given.get("read_ahead") in ("on", "off"):
            more["read_ahead"] = given["read_ahead"]
        for name, whole in (("trunk_layers", int), ("card_gb", float)):
            value = _number(_value(graph, loader, name)[0])
            more[name] = None if value is None or value < 0 else whole(value)
        if given.get("self_test") is False:
            more["self_test"] = False
        from .engine.settings import by_hand
        more.update(by_hand(**{n: given[n] for n in ("piece_tokens", "waiting_tokens", "trunk_from_ssd") if given.get(n) is not None and not _link(given[n])}))
        more.update({n: given[n] for n in ("min_bits", "keep_free_gb", "keep_experts", "top_k") if given.get(n) is not None and not _link(given[n])})
        result["files"] = given.get("experts"), given.get("trunk", "auto")
    text = wires["positive"] or next(filter(None, (_source(graph, node, n) for n in ("text", "positive", "guider"))), None)
    result["text"], result["prompts"] = _mark(graph, text) if text else None, _texts(graph, text)
    many = _count(graph, text) or 1
    if many > (clip["clips"]["value"] or 1):                         # every prompt gets its clip, whatever batch_size says
        clip["clips"] = {"value": many, "from": "one per prompt"}
    encoders = sorted(_encoders(graph, text))
    more["texts"] = max(1, len(encoders))
    read_by = [graph[e]["inputs"] for e in encoders if graph[e]["class_type"] in (ENCODE, SEVERAL)]
    if len(read_by) == len(encoders) and all(i.get("keep", True) is True and isinstance(i.get("text_encoder"), str) and not _link(i.get("references")) and not _link(i.get("clip")) for i in read_by):
        result["encoders"] = [i["text_encoder"] for i in read_by]
    shown = next((r for r in (_source(graph, graph[e], "references") for e in encoders) if r), None)
    drawn = _source(graph, node, "ref_latents")
    if shown or drawn:
        refs, read = _references(graph, drawn), _references(graph, shown)
        largest = max(refs, read, key=lambda f: f["gb"])
        more.update(reference_tokens=refs["tokens"], reference_text=read["text"] * len(result["prompts"]), reference_mp=round(largest["mp"], 2), reference_gb=round(largest["gb"], 3))
        for n, one in ((refs["pictures"], "picture"), (refs["videos"], "video"), (refs["sounds"], "sound")):
            if n:
                also.append(f"{n} reference {one}{'s' if n > 1 else ''}" + ("" if refs["sure"] or one != "picture" else " (a batch can hold more)"))
        result["references"] = _hint(refs, read)
    refiner = next((i for i, n in graph.items() if n["class_type"] == "MAGI2HomeRefiner"), None)
    if refiner:
        more["refine"] = _value(graph, refiner, "size")[0] or "about 2.1 times"
        also.append("the refiner")
    more["decode"] = any("decode" in n["class_type"].lower() for n in graph.values())
    return result


# ---- what the user typed

WORDS = {"seconds": "{:g} s", "fps": "{:g} frames per second", "clips": "{:g} clips at once", "steps": "{:g} steps", "bits": "{} bits", "card": "{}",
         "card_free_gb": "{:g} GB of free card memory", "ram_free_gb": "{:g} GB of free RAM", "ssd_gb_s": "an SSD that reads {:g} GB/s"}
PC = "card", "card_free_gb", "ram_free_gb", "ssd_gb_s"


def _typed(tried):
    """{"clip": {...}, "pc": {...}}: only values that can be typed, as numbers, without empty ones."""
    from .engine.settings import SetupError
    out, tried = {"clip": {}, "pc": {}}, tried if isinstance(tried, dict) else {}
    for part, keys in (("clip", (*DEFAULT, "weights")), ("pc", PC)):
        for key, value in (tried.get(part) or {}).items():
            if key not in keys or value is None:
                continue
            if key not in ("bits", "card", "weights"):
                value = _number(value)
                if value is None or not abs(value) < 1e9:
                    raise SetupError(f"{NAMES[key]}: write a number, not '{tried[part][key]}'.")
                value = int(value) if value == int(value) else value
            out[part][key] = value
    return out


def _bits(value):
    """What was typed for the bits -> (quality, bits) as the nodes have them."""
    text = str(value).strip().lower().replace(",", ".")
    for name, bits in QUALITY.items():
        if text == name or name != "full" and _number(text) == bits:       # 4 alone is a number like 3: fewer bits in the first step
            return name, "auto"
    return None, text


def _said(typed, known):
    """The changes in words: ["1280 × 720", "4 clips at once"]. known: the lines under 'Faster with', whose words are used again."""
    left, out = {part: dict(values) for part, values in typed.items()}, []
    for line in known:
        (part, change), = line["change"].items()
        if change and all(left[part].get(k) == v for k, v in change.items()):
            out.append(re.sub("^An? ", lambda m: m[0].lower(), line["text"]))
            left[part] = {k: v for k, v in left[part].items() if k not in change}
    clip = left["clip"]
    if "width" in clip or "height" in clip:
        out.append(" × ".join(str(clip[k]) if k in clip else f"same {k}" for k in ("width", "height")))
    single = {"clips": "one clip at a time", "steps": "1 step"}
    return out + [single[k] if v == 1 and k in single else WORDS[k].format(v) for part in left.values() for k, v in part.items() if k in WORDS]


def _places(found, typed):
    """Where the typed settings belong in the workflow: ([{node, input, value}], [those that no node there takes])."""
    places, missing = [], []
    for key, value in typed.items():
        if key == "weights":
            name, at = _installed(value), found["loader_at"]
            places += [{"node": at, "input": "experts", "value": name}, {"node": at, "input": "trunk", "value": "auto"}] if name and at else []
            missing += [] if name and at else [key]
            continue
        if key != "bits":
            node, slot = found["clip"][key].get("node"), found["clip"][key].get("input")
            places.append({"node": node, "input": slot, "value": value}) if node else missing.append(key)
            continue
        quality, bits = _bits(value)
        if found["bits_at"][0] is None and bits != "auto" or found["quality_at"][0] is None and quality:
            missing.append(key)
            continue
        for (node, slot), new in ((found["quality_at"], quality), (found["bits_at"], bits)):
            if new is not None and node:
                places.append({"node": node, "input": slot, "value": new})
    return places, missing


def _installed(weights):
    """The name in 'Load Model' of the file for a key of advice.WEIGHTS, or None if it isn't there."""
    from .engine.advice import WEIGHTS
    from .engine.download import FILES
    try:
        from . import nodes
        leaf = FILES[WEIGHTS[weights][0]].name
        return next((name for name in nodes._found("experts") if name.replace("\\", "/").split("/")[-1] == leaf), None)
    except Exception:
        return None


# ---- the answer

SWEEP = 1, 2, 4, 8
READ = "card_free_gb", "ram_free_gb"                                # what a running clip changes
_idle, _lock = {}, threading.Lock()                                  # _idle: what was read from this PC while nothing ran


def _running():
    try:
        from server import PromptServer
        return bool(PromptServer.instance.prompt_queue.currently_running)
    except Exception:                                                # without ComfyUI's server, as in the tests
        return False


def _held():
    """(whether the sampler still holds its files and RAM from the last clip, how many GB)."""
    session = sys.modules.get(f"{__package__}.engine.session")
    last = getattr(session, "_holder", lambda: None)()
    if last is None or last.loader is None:
        return False, 0.
    return True, (last.loader.host_bytes + (last.trunk.size if last.trunk else 0)) / 1e9


def _paths(one):
    """one: what find() says about a sampler."""
    names, reads = one["files"], one["pc"].get("ssd_gb_s")
    if not names or not all(isinstance(n, str) for n in names):
        return None
    try:
        from .nodes import AUTO, _files, _instead
        other = _instead(names[0], reads)
        return _files(other, AUTO, reads) if other else _files(*names, reads)
    except Exception:                                                # not installed: the formula can do without
        return None


class Fixed(str):
    """always: False where the sampler's bits choose among the planes of the file."""
    def __new__(cls, text, always):
        it = super().__new__(cls, text)
        it.always = always
        return it


def _fixed_bits(files, bits=None):
    """'2' for a file with one size for all experts, None for ours."""
    from .engine import estimate as E
    from .engine.settings import _plan
    try:
        one = files and E.one_size(files[0][0] if isinstance(files[0], (list, tuple)) else files[0], _plan(str(bits)) or None)
    except Exception:                                                # the estimate itself says what is wrong with the file
        return None
    return Fixed(f"{one['bits']:g}", "latentflow" not in one) if one else None


NAMES = {"width": "Width", "height": "Height", "seconds": "Length", "fps": "Frames per second", "steps": "Steps", "clips": "Clips at once", "bits": "Bits per weight",
         "card_free_gb": "Free card memory", "ram_free_gb": "Free RAM", "ssd_gb_s": "SSD"}


def _short(name):
    return " ".join(w for w in str(name).split() if w not in ("NVIDIA", "GeForce"))


@functools.lru_cache(maxsize=64)
def _tokens(prompt):
    from .engine.estimate import text_tokens
    return text_tokens(prompt) if prompt.strip() and not prompt.startswith("#long:") else None


def _lora_path(name):
    try:
        from . import nodes
        return str(nodes._loras().get(name) or "")
    except Exception:
        return ""


def _lora(path, strength, skip=(), mine=lambda key: True):
    """What the formula reads from the header of a LoRA file, or None if the file isn't found."""
    from .engine.estimate import lora
    try:
        return lora(path, strength, skip, mine) if path else None
    except Exception:
        return None


def _kept(found):
    """Whether every prompt was encoded in an earlier run and is still on the disk, see engine/kept_texts.py. With references, only the run can tell."""
    prompts, encoders = found["prompts"], set(found["encoders"])
    if len(encoders) != 1 or None in prompts:
        return False
    try:
        from comfy import model_management as mm
        from . import nodes
        from .engine import kept_texts, long_times
        prompts = [long_times.told(p)[0] for p in prompts]
        return all(os.path.exists(path) for path in kept_texts.paths(nodes._text_path(*encoders), prompts, (), mm.get_torch_device()))
    except Exception:                                                # it only makes the estimate a little too long
        return False


def _wish(found, typed, real, warm=False, encoded=None, begun=False):
    """"clip" of the request for the formula."""
    clip = {k: v["value"] for k, v in found["clip"].items() if k != "bits"}
    wish = {**found["request"], "warm": warm, "begun": begun, "same_prompt": warm and encoded is not None and encoded == found["text"] or _kept(found), **clip, **{k: v for k, v in typed.items() if k != "bits"}}
    if wish.get("loras"):
        from .engine.lora import layer_shares, mine, specs_of
        from .engine.settings import silent
        from .engine.when import level_at
        read = []
        for (name, strength), spec in zip(wish["loras"], wish.pop("lora_specs")):
            path = _lora_path(name)
            try:
                skip = silent(layer_shares)(spec["skip_layers"], path)[0]
            except ValueError:
                read.append(dict(invalid_skip=True))
                continue
            part = spec.get("start_percent", 0.), spec.get("end_percent", 1.)
            try:
                sets = specs_of(path, strength, start=part[0], end=part[1])          # a file can hold several
            except (ValueError, OSError):                            # not there, or not readable
                sets = [dict(strength=strength, **({} if part == (0, 1) else {"noise": tuple(map(level_at, part))}))]
            for one in sets:
                header = _lora(path, one["strength"], skip, **({"mine": mine(one)} if "set" in one else {}))
                if header is None:
                    header = dict(rank=32, matrices=4 * (40 - len(skip)), assumed=True)
                read.append({**header, **{k: spec[k] for k in ("path", "first", "last", "kinds", "beside") if k in spec}, "strength": one["strength"], **{k: one[k] for k in ("noise", "most", "on_own") if k in one}})
        wish["loras"] = read
    counts = [_tokens(p) for p in found["prompts"] if p]
    wish["text_tokens"] = real.get("text_tokens") or (round(sum(counts) / len(counts)) if counts and all(counts) else None)
    if wish["texts"] > 1 and "clips" in typed:
        wish["texts"] = max(1, typed["clips"])                       # every clip has its own prompt there
    if "seconds" in typed or "fps" in typed:
        wish["latent_frames"] = None
    if "steps" in typed:
        wish["sigmas"] = None
    if "bits" in typed:
        quality, wish["bits"] = _bits(typed["bits"])
        wish["quality"] = quality or wish["quality"]
    return wish


def _name(found, i):
    """What a generation is called: its own title, or how its prompt starts."""
    title, words = found.get("title") or "", " ".join((found["prompts"][0] or "").split())
    if title and not title.startswith("MAGI-2 Home Generation"):
        return title
    return (words if len(words) <= 44 else words[:44].rsplit(" ", 1)[0] + " …") if words and not words.startswith("#long:") else f"Generation {i}"


def answer(graph, tried=None, sampler=None, encoded=None, me=None, real=None, begun=False, help=False):
    """Everything that the node shows, as plain values. tried: {"clip", "pc"} typed by the user. encoded: "text" of the last finished run, whose encoded
    prompt ComfyUI still has. real: what this node saw during a run, see _real(). With a "key" it counts only as long as the settings are the same.
    begun: the text is encoded already, so the free memory is what the sampler will find. help: also what would make the clip faster, and the best values for this PC."""
    from .engine import advice, estimate as E
    from .engine.layout import clip_frames
    from .engine.settings import SetupError
    found, busy, (warm, held) = find(graph, sampler, me), _running(), _held()
    clip, several = found["clip"], found["generations"]
    stamp = zlib.crc32(json.dumps(_same([[[v["value"] for v in one["clip"].values()], one["request"], one["text"], one["latent_key"]] for one in several or [found]]), sort_keys=True, default=str).encode())
    real = dict(real or {})
    if real.pop("key", stamp) != stamp or several:                   # with several generations the wires show only one of them
        real = {}
    for key in ("width", "height", "fps", "clips"):
        if key in real:
            clip[key]["value"] = real[key]
    if "width" in real:
        clip.update({k: {**v, "from": "from the latent"} for k, v in clip.items() if k in ("width", "height", "seconds", "fps") and v["from"] == "assumed"})
    written, rate, more = clip["seconds"]["value"], clip["fps"]["value"], found["request"]
    if "latent_frames" in real and (more.get("latent_frames") or clip_frames(written, rate, more.get("first_frame"), more.get("last_frame"))[0]) != real["latent_frames"]:
        found["request"]["latent_frames"] = real["latent_frames"]    # otherwise keep the length as the user wrote it
        clip["seconds"] = {**clip["seconds"], "value": round(max(0, (real["latent_frames"] - 1) * 4 - 1) / clip["fps"]["value"], 2), "from": "from the latent"}
    files = _paths(found)
    for one in (found, *several):                                    # a file with one size for all experts: the quality of the sampler changes nothing
        fixed = _fixed_bits(_paths(one), one["request"].get("bits"))
        if fixed:
            one["clip"]["bits"] = {**one["clip"]["bits"], "value": str(fixed), "from": "set by the file", "fixed": fixed.always}
    out = {k: found[k] for k in ("samplers", "sampler", "clip", "also", "text", "latent", "references")}
    from .engine.readiness import check_files
    out["files"] = check_files(graph, found)
    if out["files"]["max_bits"]:
        for one in (found, *several):
            one["request"]["max_bits"] = out["files"]["max_bits"]
    if several or "width" in real:
        out["latent"] = ""
    out.update(key=stamp, checked=bool(real), tried=None, tries=[], set=[], missing=[], generations=[{"id": one["id"], "name": _name(one, i + 1), **{k: v["value"] for k, v in one["clip"].items()}} for i, one in enumerate(several)], cards=[c["name"] for c in E.cards()], busy="running" if busy else None)

    def ask(typed, quick=False):
        old = {k: v for k, v in _idle.items() if k not in typed["pc"] and not ("card" in typed["pc"] and k.startswith("card"))} if busy else {}
        pc = {**{k: v["value"] for k, v in old.items() if k != "card"}, **{k: v for k, v in found["pc"].items() if v}, **typed["pc"]}
        mine = out["now"]["pc"].get("ssd_gb_s", {}) if "card" in typed["pc"] and out.get("now") else {}
        same = "ssd_gb_s" not in pc and mine.get("from") in ("measured", "learned")
        if same:                                                     # another card in this PC: its SSD stays
            pc["ssd_gb_s"] = out["now"]["pc"].get("reads_gb_s", mine)["value"]
        request = {"clip": _wish(found, typed["clip"], real, warm, encoded, begun), "pc": pc, "quick": quick}
        if several:
            each = [_wish(one, {}, {}, warm, encoded, begun) for one in several]
            request["at_once"] = found["at_once"]
            request["generations"] = [{k: v for k, v in one.items() if v != request["clip"].get(k)} for one in each]
            request["clip"]["texts"] = len({one["text"] for one in several})
        elif not quick and (not out["sampler"] or len(clip["clips"]) > 2 or clip["clips"]["from"]):          # something here can make several clips at once
            request["sweep"] = SWEEP
        try:
            r = E.estimate(request, files, held=held)
        except SetupError as e:
            return {"fits": False, "wrong": True, "why": str(e), "pc": {}}
        r["pc"].update({k: v for k, v in old.items() if not found["pc"].get(k)})                          # so that it says where a value came from
        if r["pc"].get("card", {}).get("value"):
            r["pc"]["card"]["value"] = _short(r["pc"]["card"]["value"])
        if same:
            r["pc"]["ssd_gb_s"] = mine
        if found["pc"].get("ssd_gb_s") and "ssd_gb_s" not in typed["pc"]:
            r["pc"]["ssd_gb_s"]["from"] = "Load Model"
        return r

    now = out["now"] = ask({"clip": {}, "pc": {}})
    out["test_unavailable"] = _test_reason(out)
    out["test_seconds"] = now.get("probe_seconds")
    if not busy and now["pc"]:
        _idle.clear()
        _idle.update({k: v for k, v in now["pc"].items() if k in READ and v.get("value") is not None})
    now["faster"] = [f for f in now.get("faster", ()) if "clips" not in f["change"].get("clip", {}) and not (several and "clip" in f["change"])]      # "sweep" shows the clips
    try:
        typed = _typed(tried)
    except SetupError as e:
        return {**out, "tried": {"fits": False, "wrong": True, "why": str(e), "pc": now["pc"]}, "tries": ["a value that is not a number"]}
    if several:
        typed["clip"] = {}
    if clip["bits"].get("fixed"):
        typed["clip"].pop("bits", None)
    if typed["clip"] or typed["pc"]:
        out["tried"], out["tries"] = ask(typed), _said(typed, (*now.get("faster", ()), *advice.said()))
        out["tried"]["pc"] = out["tried"]["pc"] or {**now["pc"], **{k: {"value": v, "from": "typed"} for k, v in typed["pc"].items()}}
        out["clip"] = {k: {**v, "value": typed["clip"].get(k, v["value"])} for k, v in out["clip"].items()}
        if out["sampler"]:
            out["set"], out["missing"] = _places(found, typed["clip"])
    if help and not now.get("wrong"):
        out["help"] = _helps(found, typed, out, ask, several)
        out["best"] = _best(graph, out, typed["pc"], dict(sampler=sampler, encoded=encoded, me=me)) if out["sampler"] and not busy and (typed["pc"] or now["pc"].get("card", {}).get("value")) else None
    return out


def _helps(found, typed, out, ask, several):
    """advice.helps() for this workflow, on top of the PC that was typed."""
    from .engine import advice, estimate as E
    base = out["tried"] or out["now"]
    pc = {k: v.get("value") for k, v in base["pc"].items() if isinstance(v, dict)}
    fixed = _fixed_bits(_paths(found))
    weights = None if several else typed["clip"].get("weights") or {None: "ours", "2": "qtip", "1.583": "qtip15", "4": "w4a8"}.get(fixed)

    def tried(change):
        return ask({part: {k: v for k, v in {**typed[part], **change[part]}.items() if v is not None} for part in ("clip", "pc")}, quick=True)

    rows = advice.helps(tried, base, advice.rows(pc, weights, E._known), [f for f in base.get("faster", ()) if f["kind"] == "setting" and "pc" in f["change"]])
    for row in rows:
        if "weights" in row.get("change", {}).get("clip", {}):
            row["installed"] = _installed(row["change"]["clip"]["weights"]) is not None
        if row["group"] == "ram" and row.get("nothing") and pc.get("ram_gb"):
            row["text"] = "More RAM, as long as ram_gb sets a limit"
    return rows


def _best(graph, out, pc, how):
    """advice.best() for this workflow, on this PC or on the one that was typed."""
    from .engine import advice
    graph = {str(k): {**n, "class_type": str(n.get("class_type")), "inputs": n.get("inputs") or {}} for k, n in graph.items() if isinstance(n, dict)}

    def largest(changed, now):
        clip = (now.get("largest") or {}).get("clip")
        if not clip:
            return [], now
        a = answer(changed, {"clip": clip, "pc": pc}, **how)
        if a["missing"] or not a["set"] or not a["tried"]["fits"]:
            return [], now
        old = {(s["node"], s["input"]): changed[s["node"]]["inputs"].get(s["input"]) for s in a["set"]}
        return [{**s, "old": old[s["node"], s["input"]], "text": f"{s['input']} {old[s['node'], s['input']]} → {s['value']}"} for s in a["set"]], a["tried"]

    def ask(g):
        a = answer(g, {"pc": pc}, **how)
        return a["tried"] or a["now"]

    return advice.best(graph, [out["sampler"]], ask, _value, _above, largest)


def words(seconds, rough=True):
    """402 -> '6 min 40 s'. The same as time() in web/panel.js."""
    if rough:
        step = 1 if seconds < 60 else 5 if seconds < 180 else 10 if seconds < 3600 else 60
        seconds = step * int(seconds / step + .5)
    seconds = max(1, int(seconds + .5))
    hours, minutes, rest = seconds // 3600, seconds % 3600 // 60, seconds % 60
    if hours:
        return f"{hours} h" + (f" {minutes} min" if minutes else "")
    return (f"{minutes} min" + (f" {rest} s" if rest else "")) if minutes else f"{rest} s"


def sentence(a):
    r, clips = a["tried"] or a["now"], a["clip"]["clips"]["value"]
    begin = f"What if: {', '.join(a['tries'])}. " if a["tries"] else ""
    if a.get("files", {}).get("ready") is False:
        begin += "Check the required files before running. "
    if not r["fits"]:
        return begin + r["why"]
    rough, whole = not r.get("exact", True), r["total_s"] / r["per_clip_s"]
    if a["generations"]:
        between = f"Between {words(r['low_s'] * whole)} and {words(r['high_s'] * whole)}"
        return f"{begin}{between if rough else words(r['total_s'])} for all {len(a['generations'])} generations. {r['sentence']}"
    if rough:
        return f"{begin}Between {words(r['low_s'])} and {words(r['high_s'])} per clip. {r['note']} {r['sentence']}"
    return (f"{begin}{words(r['per_clip_s'])} per clip" + (f", {words(r['total_s'])} for all {clips}" if clips > 1 else "")
            + f". Between {words(r['low_s'])} and {words(r['high_s'])} per clip. {r['sentence']}")


# ---- the node

def _real(model, positive, latent):
    """What only the run knows for sure: the tokens of the prompt, and what is in the latent."""
    from .engine.estimate import request
    seen = request(model or {}, positive, latent)[0]["clip"]
    return {k: seen[k] for k in ("text_tokens", "width", "height", "fps", "clips", "latent_frames") if seen.get(k) is not None}


class MAGI2HomeTimeEstimate:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL,MODEL", "CONDITIONING,MAGI2_TEXT,MAGI2_COND", "LATENT", "STRING", "FLOAT")
    RETURN_NAMES = (*PASS, "text", "seconds_per_clip")
    OUTPUT_TOOLTIPS = ("The same model, for the sampler.", "The same prompt, for the sampler.", "The same latent, for the sampler.", "The estimate in a few sentences.", "0 if the clip does not fit.")
    FUNCTION = "run"
    DESCRIPTION = ("Shows how long a clip will take before you make it. Put it in front of the sampler: model, prompt and latent go through it unchanged. "
                   "Without wires it finds the MAGI-2 sampler by itself.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {
            "model": (cls.RETURN_TYPES[0], {"tooltip": "The model that the sampler will get, with its LoRA and settings."}),
            "positive": (cls.RETURN_TYPES[1], {"tooltip": "The encoded prompt. With much RAM, connect it to the sampler directly instead: the model is then read while the prompt is encoded, and the estimate still finds the prompt."}),
            "latent_image": (cls.RETURN_TYPES[2], {"tooltip": "Size, length and clips at once."}),
        }, "hidden": {"prompt": "PROMPT", "node_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, node_id=None, **inputs):
        """Changes only with the settings of the one sampler behind this node. That sampler then runs again anyway, so this never throws a finished clip away."""
        try:
            from server import PromptServer
            prompt = next(iter(PromptServer.instance.prompt_queue.currently_running.values()))[2]
            graph = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in prompt.items()}
            fed = _fed(graph, str(node_id))
            if len(fed) > 1:
                return ""
            found = find(prompt, None, node_id)
            return json.dumps([{k: v["value"] for k, v in found["clip"].items()}, {k: v for k, v in found["request"].items() if k != "decode"}], sort_keys=True, default=str)
        except Exception:                                            # ComfyUI would run everything behind this node again
            return ""

    def run(self, model=None, positive=None, latent_image=None, prompt=None, node_id=None):
        given, prompt = (model, positive, latent_image), prompt or {}
        for node in prompt.values():
            for value in node["inputs"].values():
                if _link(value) and str(value[0]) == str(node_id) and value[1] < len(PASS) and given[value[1]] is None:
                    raise ValueError(f"The output {PASS[value[1]]} of 'MAGI-2 Home Time Estimate' is in use, but nothing is connected to its input {PASS[value[1]]}.")
        text, seconds, news = "", 0., {}
        try:                                                         # whatever goes wrong here, the clip is made
            real = _real(model, positive, latent_image)
            with _lock:
                before, a = (answer(prompt, me=node_id, real=x, begun=positive is not None) for x in (None, real))
            text, news = sentence(a), {"real": {**real, "key": a["key"]}}
            if a["now"]["fits"] and a["sampler"] and not a["generations"]:
                news.update(sampler=a["sampler"], steps_s=next((p["s"] for p in a["now"].get("parts", []) if p["key"] == "steps"), None))
            old, new = (words(x["now"]["per_clip_s"]) if x["now"]["fits"] else "may not fit" for x in (before, a))
            seconds = float(a["now"]["per_clip_s"]) if a["now"]["fits"] else 0.
            news["note"] = "Checked in the last run with the real prompt and latent." if old == new else f"With the real prompt and latent: {new}, not {old}."
            log.info("Time estimate: %s", text)
        except Exception as e:
            log.exception("The time estimate failed. The clip is made all the same.")
            news = {"note": f"No check in the last run: {e}"}
        return {"ui": {"magi2_estimate": [news]}, "result": (*given, text, seconds)}


NODE_CLASS_MAPPINGS = {"MAGI2HomeTimeEstimate": MAGI2HomeTimeEstimate}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeTimeEstimate": "MAGI-2 Home Time Estimate"}


# ---- the page asks here

def _ask(body):
    with _lock:
        return answer(body.get("graph") or {}, body.get("what_if"), body.get("sampler"), body.get("encoded"), body.get("me"), body.get("real"), help=bool(body.get("help")))


_gpu = threading.Lock()
_testing = None


def _queued():
    try:
        from server import PromptServer
        return bool(PromptServer.instance.prompt_queue.get_tasks_remaining())
    except (ImportError, AttributeError):
        return _running()


def _test_reason(a):
    from .engine.probe import MAX_TOKENS, MAX_ESTIMATE
    r = a["now"]
    if not a["sampler"] or a["latent"]:
        return "Connect a sampler and a latent of known size."
    if a["generations"] or a["clip"]["clips"]["value"] != 1:
        return "Test one clip at a time."
    if not r.get("probe_sizes"):
        return "A valid plan on this PC is required for the test."
    tokens = sum(r["probe_sizes"])
    if tokens > MAX_TOKENS:
        return f"The test allows {MAX_TOKENS:,} tokens. This clip needs {tokens:,}."
    if r["probe_seconds"] > MAX_ESTIMATE:
        return f"The estimated step exceeds the {MAX_ESTIMATE} second test limit."
    return None


def _test_full_size(body):
    global _testing
    key = body.get("test_id")
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        return dict(status="invalid", message="Invalid test ID.")
    if not _gpu.acquire(False):
        return dict(status="busy", message="A test is already running.")
    try:
        stop = threading.Event()
        _testing = key, stop
        if _queued():
            return dict(status="busy", message="Wait until the ComfyUI queue is empty.")
        a = _ask({**body, "help": False})                                               # compute sizes here, never take token counts from the page
        if a["tried"] or a["test_unavailable"]:
            return dict(status="limit", message=a["test_unavailable"] or "Apply or undo the changes before testing.")
        from comfy import model_management as mm
        from .engine import give_back, probe
        give_back.make_room(mm, 1e30, mm.get_torch_device())                            # what stays there for the next clip would count as taken
        r = probe.run(mm.get_torch_device(), a["now"]["probe_sizes"], stop.is_set, _queued)
        if r["status"] == "ok":
            w, h = (a["clip"][k]["value"] for k in ("width", "height"))
            r["message"] = (f"One test step at {w} × {h}, {r['tokens']:,} tokens, took {r['seconds']:.1f} s. "
                            f"It took {r['peak_gb']:.2f} GB of the card. The whole clip can need more.")
        return r
    finally:
        _testing = None
        _gpu.release()


def _cancel_full_size(body):
    current = _testing
    if current and current[0] == body.get("id"):
        current[1].set()
        return {"status": "cancelling"}
    return {"status": "idle"}


def _measure(body):
    from comfy import model_management as mm
    from .engine import give_back, measure
    from .engine.estimate import folder
    if not _gpu.acquire(False):
        return {"error": "A test is already running."}
    try:
        with _lock:
            if _queued():
                return {"error": "Wait until the ComfyUI queue is empty."}
            found = find(body.get("graph") or {}, body.get("sampler"), body.get("me"))
            give_back.make_room(mm, 1e30, mm.get_torch_device())
            return measure.measure(mm.get_torch_device(), _paths(found), folder(), clip=_wish(found, {}, {}))
    finally:
        _gpu.release()


def routes(server):
    from aiohttp import web

    async def reply(request, work):
        """The work runs in a thread, so that the page stays quick."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response({"error": "The request holds no JSON object."}, status=400)
        try:
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, work, body))
        except Exception as e:
            from .engine.settings import SetupError
            if not isinstance(e, SetupError):
                log.warning("The time estimate failed (%s)", type(e).__name__)
                return web.json_response({"error": "Could not check the workflow. Check the connections and values."}, status=500)
            return web.json_response({"error": str(e)}, status=400)

    @server.routes.post("/magi2_home/estimate")
    async def estimate(request):
        return await reply(request, _ask)

    @server.routes.post("/magi2_home/test_full_size")
    async def test_full_size(request):
        return await reply(request, _test_full_size)

    @server.routes.post("/magi2_home/cancel_full_size")
    async def cancel_full_size(request):
        return await reply(request, _cancel_full_size)

    @server.routes.post("/magi2_home/measure")
    async def measure(request):
        if _running():
            return web.json_response({"error": "A workflow is running. Measure this PC when it has finished."}, status=409)
        return await reply(request, _measure)


try:
    from server import PromptServer
    if getattr(PromptServer, "instance", None):
        routes(PromptServer.instance)
except ImportError:                                                  # the tests import this file without ComfyUI
    pass
