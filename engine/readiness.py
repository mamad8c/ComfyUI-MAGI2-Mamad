"""Downloads for the selected sampler. Check names, headers and lengths only.
No tensor reads, model loading, network calls or paths supplied by the browser."""
import functools
import struct
from pathlib import Path

from .. import nodes as N
from . import download, entropack, one_size, pieces
from .files import SafeFile

WAN, EAR = Path(N.WAN).name, N.SOUND_FILES[0]
DOWNLOADS = {file.name: (round(file.size / 1e9, 1 if file.size > 1e9 else 3), download.link(file)) for file in download.FILES.values()}


def _base(name):
    if not isinstance(name, str):
        return ""
    name = name.replace("\\", "/")
    if name.startswith("/") or ":" in name or ".." in name.split("/") or any(ord(c) < 32 for c in name):
        return ""
    return name.rsplit("/", 1)[-1]


@functools.lru_cache(128)
def _header(path, size, mtime, role):
    if size < 8:
        return "incomplete", None
    if path.suffix.lower() != ".safetensors":
        return "unverified", None
    try:
        file = SafeFile(path)
    except (ValueError, KeyError, TypeError, IndexError, struct.error):
        return "incomplete", None
    if not file.complete or not file.at:
        return "incomplete", None
    if role == "LoRA":
        from .lora import check
        try:
            check(path)
        except ValueError:
            return "unverified", None
    if pieces.is_whole(file):
        return "ready", "whole"
    if one_size.is_one(path) or entropack._MARK in file.at:          # in parts: the one that holds layer 2
        return "ready", "fixed"
    for tag in pieces.TAGS:
        if pieces._name(2, "experts.codes_" + tag) in file.at:
            return "ready", tag
    return "ready", None


def _inspect(path, role):
    """State, installed bytes, model form. Shards are a single choice in Load Model."""
    if not path:
        return "missing", 0, None
    path = Path(path)
    try:
        if path.is_dir():
            from . import latentflow
            if role == "Model" and latentflow.is_latentflow(path):
                try:
                    return "ready", int(latentflow.read_index(path)["gb"] * 1e9), "fixed"
                except ValueError:
                    return "incomplete", 0, "fixed"
            if role != "Model" or not (path / "model.safetensors.index.json").is_file():
                return "unverified", 0, None
            parts = [_inspect(p, "Shard") for p in one_size.parts(path)]
            size = sum(p[1] for p in parts)
            if not parts or any(p[0] != "ready" for p in parts):
                return "incomplete", size, "fixed"
            return ("ready" if any(p[2] == "fixed" for p in parts) else "unverified"), size, "fixed"
        stat = path.stat()
        size = stat.st_size
        if role == "Audio VAE":                   # Never unpickle a file in a panel request.
            return ("ready" if size >= 550_000_000 else "incomplete"), size, None
        state, form = _header(path, size, stat.st_mtime_ns, role)
        if role == "Model" and state == "ready" and form not in ("fixed", "whole", "1bit"):
            state = "unverified"
        return state, size, form
    except FileNotFoundError:
        return "missing", 0, None
    except (OSError, ValueError, KeyError, TypeError):
        return "unverified", 0, None


def _partners(path, name):
    """Match nodes._path. Only a discovered path can be used to probe siblings."""
    import folder_paths
    known = folder_paths.get_filename_list("diffusion_models")
    for sibling in pieces.partners(path or _base(name))[1:]:
        leaf = Path(sibling).name
        if path and Path(sibling).is_file():
            yield leaf, sibling
        else:
            registered = next((n for n in known if _base(n) == leaf), None)
            yield leaf, folder_paths.get_full_path("diffusion_models", registered) if registered else None


def _alternative(models):
    for other, candidate in models.items():
        state, _, variant = _inspect(candidate, "Model")
        if state != "ready":
            continue
        if variant in ("fixed", "whole"):
            return _base(other)
        if variant == "1bit":
            try:
                paths, trunk = N._files(other, N.AUTO)
            except (OSError, RuntimeError):
                continue
            if not paths[1] or _inspect(trunk, "Trunk")[0] != "ready":
                continue
            parts = [_inspect(p, "Experts") for p in paths if p]
            if all(state == "ready" and form == tag for (state, _, form), tag in zip(parts, pieces.TAGS)):
                return _base(other)
    return None


def _requirements(graph, at):
    """Only dependencies above the sampler and VAEs used to decode its outputs."""
    from ..nodes_estimate import MODEL, SEVERAL, _above, _link, _one_each, _source
    graph = _one_each(graph)
    above = _above(graph, at)
    audio = conditional = False
    for key in sorted(above | N._after(graph, at)):
        node = graph[key]
        kind, inputs = node["class_type"], node["inputs"]
        if key in above:
            if kind in ("MAGI2HomeTextEncode", SEVERAL, MODEL) and not _link(inputs.get("clip")):
                yield "Text encoder", inputs.get("text_encoder")
            if kind in ("MAGI2HomeLoadLoRA", "LoraLoader", "LoraLoaderModelOnly"):
                yield "LoRA", inputs.get("lora_name")
            if kind == "CLIPLoader":
                yield "Text encoder", inputs.get("clip_name")
            if kind == "VAELoader":
                yield "Video VAE", inputs.get("vae_name")
            if kind == "MAGI2HomeEmptyLatent" and _link(inputs.get("guide_audio")):
                audio = True
            if kind == "MAGI2HomeEncodeReferences":
                for ref in _above(graph, key):
                    if graph[ref]["class_type"] == "MAGI2HomeReference":
                        given = graph[ref]["inputs"]
                        audio |= _link(given.get("audio"))
                        conditional |= _link(given.get("video")) and bool(given.get("video_sound", True))
        if kind in ("MAGI2HomeDecode", "VAEDecode", "VAEDecodeTiled") or key in above and kind == "MAGI2HomeEncodeReferences":
            audio |= kind == "MAGI2HomeDecode"
            source = graph.get(_source(graph, node, "vae"), {})
            yield "Video VAE", source.get("inputs", {}).get("vae_name")
        for value in inputs.values():
            if _link(value) and value[1] == 2 and graph.get(str(value[0]), {}).get("class_type") == MODEL:
                audio = True
    if audio or conditional:
        yield "Audio VAE", EAR if audio else "conditional"


def check_files(graph, found):
    """JSON for the panel. None means a what-if or an unresolved file, False requires action."""
    items = []
    result = dict(ready=None, items=items, max_bits=None)
    at = found.get("sampler")
    if not at and not found.get("files"):
        return result

    def add(role, name, path, optional=False, note=""):
        state, size, form = _inspect(path, role)
        label = _base(name)
        if not label:
            state, label, note = "missing" if name else "unverified", role, "Check the connected loader."
        gb, url = DOWNLOADS.get(label, (None, None))
        if state == "incomplete" and not note:
            note = "Download this file again."
        if state == "unverified" and not note:
            note = "Check that this file is compatible with MAGI-2."
        item = dict(role=role, name=label, state=state, optional=optional, note=note,
                    gb=round(size / 1e9, 3) if size and state == "ready" else gb, url=url)
        items.append(item)
        return item, form

    try:
        import folder_paths as folders
        from ..preset_node import plain
        graph = plain({str(k): dict(class_type=n.get("class_type"), inputs=n.get("inputs") or {}) for k, n in graph.items() if isinstance(n, dict)})
        models = N._found("experts")
        trunks, alternative = None, None
        seen = set()
        for one in found.get("generations") or [found]:
            name, trunk = one.get("files") or (None, None)
            name, trunk = [v if isinstance(v, str) else None for v in (name, trunk)]
            automatic, lost, reads = name == N.AUTO, None, (one.get("pc") or {}).get("ssd_gb_s")
            if automatic:
                name = N._best(models, reads)[0] or N.MODEL
            elif name and (other := N._instead(name, reads)):               # the sampler does the same, and says so
                lost, name, trunk = _base(name), other, N.AUTO
            if (name, trunk) in seen:
                continue
            seen.add((name, trunk))
            path = models.get(name)
            item, form = add("Model", name, path)
            if lost:
                item["note"] = f"Instead of {lost}, which is not installed."
            if automatic and item["state"] == "ready":
                item["note"] = "Selected automatically: " + ("the only weights installed." if len(models) == 1 else "made for these nodes, so 'quality' and 'bits' work." if form != "fixed"
                                                             else "the smallest installed, so it is read fastest." if name == N._best(models, N.ANY)[0] else "4 bits or more, and your SSD is fast enough for them.")
            elif automatic and item["state"] == "missing":
                item.update(any=True, note="Any weights for MAGI-2 will do. 'Load Model' offers those that fit your SSD.")
            split = form == "1bit" or (not form and "experts_1bit" in _base(name).lower())
            if item["state"] in ("missing", "incomplete") and _base(name):
                if alternative is None:
                    alternative = _alternative(models) or ""
                if alternative:
                    if item["state"] == "missing":
                        item["state"] = "alternative"
                    item.update(note=f"Choose {alternative} in Load Model and set trunk to auto.", use=alternative)
            if split:
                for i, (leaf, part) in enumerate(_partners(path, name), 1):
                    row, tag = add("Experts", leaf, part, optional=i == 2 and not part)
                    if row["optional"]:
                        row["note"] = "Without this file, experts use at most 2 bits."
                        result["max_bits"] = 2
                    elif row["state"] == "ready" and tag != pieces.TAGS[i]:
                        row.update(state="unverified", note="Check the precision of this experts file.")
            if split or (name and trunk != N.AUTO):
                if trunks is None:
                    trunks = N._found("trunk")
                if trunk == N.AUTO:
                    trunk = N.TRUNK if N.TRUNK in trunks or not trunks else next(iter(trunks))
                row, _ = add("Trunk", trunk, trunks.get(trunk))
                if row["state"] == "missing" and form in ("fixed", "whole") and item["state"] == "ready":
                    row.update(state="alternative", note="Set trunk to auto in Load Model to use the included trunk.")

        checked, loras = set(), None
        for role, name in _requirements(graph, at) if at else ():
            name = name if isinstance(name, str) else None
            if (role, name) in checked:
                continue
            checked.add((role, name))
            if role == "Audio VAE":
                try:
                    path = N._part(EAR, "makes the sound")
                except FileNotFoundError:
                    path = None
                add(role, EAR, path, name == "conditional", "Needed if the reference video contains sound." if name == "conditional" else "")
            elif role == "LoRA":
                if loras is None:
                    loras = N._loras()
                add(role, name, loras.get(name))
            else:
                folder = "text_encoders" if role == "Text encoder" else "vae"
                known = folders.get_filename_list(folder)
                other = N._text_instead(name) if role == "Text encoder" and name else None
                lost, name = (_base(name), other) if other else (None, next((n for n in known if N._plain(n) == N._plain(name)), name) if role == "Text encoder" and name else name)
                path = folders.get_full_path(folder, name) if name in known else None
                row, _ = add(role, name, path)
                if lost and lost != _base(name) and row["state"] == "ready":
                    row["note"] = f"Instead of {lost}, which is not installed."
                if row["state"] == "missing" and _base(name):
                    choices = N._texts() if folder == "text_encoders" else [s for s in known if _base(s) == WAN]
                    for choice in choices:
                        if choice in known and _inspect(folders.get_full_path(folder, choice), role)[0] == "ready":
                            row.update(state="alternative", note=f"Choose {_base(choice)} in the {role.lower()} loader.", use=_base(choice))
                            break
    except (ImportError, AttributeError, OSError, KeyError, ValueError, TypeError, struct.error):
        add("Inventory", None, None)[0]["note"] = "Could not check the ComfyUI model folders."
    states = {row["state"] for row in items if not row["optional"]}
    result["ready"] = False if states & {"missing", "incomplete", "alternative"} else True if states == {"ready"} else None
    return result
