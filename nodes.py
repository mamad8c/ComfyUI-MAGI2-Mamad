"""The four nodes: Load Model, Text Encode, Sampler, Decode. Loading this file opens no model and does not touch the card."""
import contextlib
import logging
import os
import re
import sys
import threading
import time
from functools import partial
from pathlib import Path

from .engine import actual, anywhere, download
from .engine.layout import ALONE, STILL
from .engine.alisson import SOUND_FILES, TEXT_TYPES, Samples, Text, clips, frame_size, is_theirs, own_encoder, references_wire
from .engine.labels import CONVERT, CONVERT_TOOLTIP
from .engine.partial import NAME as CUT, added
from .engine.sound_finish import MAX_TREBLE_DB
from .prompt_node import rendered

log = logging.getLogger("MAGI-2 Home")
HERE = Path(__file__).parent
MODEL, TRUNK, QWEN = (download.FILES[key].name for key in ("ours", "trunk", "text"))          # shown when nothing is installed yet
AUTO = "auto"
SIZES = {f.name: f" ({download.gb(f.size)})" for f in download.FILES.values()}
PRESS = "Press Download in 'Load Model'. Or "                         # before the way by hand
TEXTS = "magi2_texts"                                                # in a CONDITIONING: the prompts of several clips
DOWNLOAD, THEIRS = "https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit", "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI"
CONVROT_NAME = "MAGI-2-INT4-ConvRot"
CONVROT_DOWNLOAD = f"https://huggingface.co/mesmertech/{CONVROT_NAME}"


def _roots():
    """ComfyUI/models/magi2 and every 'magi2' folder of extra_model_paths.yaml."""
    import folder_paths
    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


# ---- finding the files. ComfyUI asks for the lists at its start, at every refresh and several times before a run, and a folder may lie on a slow or dead network drive

WAIT, FRESH = 2., 1.                                                 # seconds that a folder gets for its answer, and for which the answer counts as new
EXPERTS, PART = re.compile(r"1-2-4bit|experts_1bit|magi2.*(qtip|w[3-6]a8|e8p)"), re.compile(r"-\d+-of-\d+\.safetensors$")
ENTROPACK = re.compile(r"entropack_\d+(?:\.\d+)?b_unified\.safetensors")
FOLDER, INDEX = re.compile("magi|qtip|w4a8|entropack|expert|trunk|^lf_"), "model.safetensors.index.json"         # names of subfolders that we open ourselves; ComfyUI's list covers the others
_lock, _known, _asked, _warned = threading.Lock(), {}, {}, set()     # what -> (when, last answer), what -> (thread, since) as long as it has not answered
_listings, _there, _models, _faults, _since, _fitting = {}, set(), {}, {}, {}, [None, None]


def _ask(questions, wait=None):
    """The answers to {what: question}, all asked at the same time. Each has a thread of its own, because a dead network drive can hold it for minutes. One that takes
    longer than WAIT (or `wait`) or fails leaves its last answer, None if there is none. Its late answer counts as soon as it comes; until then nobody waits for it again."""
    def warn(what, why):
        if what not in _warned:
            _warned.add(what)
            log.warning("%s %s. Until it answers, its last known files count. If one is missing, refresh the page later.", what, why)

    def work(what, question):
        answer = _known.get(what, (0, None))[1]
        try:
            answer = question()
        except Exception as e:
            warn(what, f"cannot be read ({e})")
        with _lock:
            _known[what] = time.monotonic(), answer
            del _asked[what]

    with _lock:
        for what, question in questions.items():
            if what not in _asked and (what not in _known or time.monotonic() - _known[what][0] >= FRESH):
                thread = threading.Thread(target=work, args=(what, question), daemon=True)            # daemon: ComfyUI can close without the answer
                _asked[what] = thread, time.monotonic()
                thread.start()
        waiting = {what: _asked[what] for what in questions if what in _asked}
    wait = WAIT if wait is None else wait
    for what, (thread, since) in waiting.items():
        thread.join(max(0, since + wait - time.monotonic()))
        if wait and thread.is_alive():
            warn(what, f"has not answered within {wait:g} s")
    return [_known.get(what, (0, None))[1] for what in questions]


anywhere.ask, anywhere.forget = _ask, _known.pop


def _listing(folder):
    """What a folder holds: name -> "" for a file, "folder", or "link" to a folder. Read again only if its date has changed. A date of the last seconds is not
    trusted: another file could still get the same one."""
    date = os.stat(folder).st_mtime_ns
    old = _listings.get(folder)
    if old and old[0] == date:
        return old[1]
    names, whole = {}, True
    with os.scandir(folder) as entries:
        for e in entries:
            try:
                if e.is_dir():
                    names[e.name] = "link" if e.is_symlink() else "folder"
                elif e.is_file():
                    names[e.name] = ""
                else:
                    whole = False
            except OSError:
                whole = False
    if whole and time.time_ns() - date > 3e9:                         # not with a link that leads nowhere: its target can come back without a new date here
        _listings[folder] = date, names
    return names


def _top(folder):
    """_listing() of a folder for models. One that does not exist or was deleted is empty. If its drive has gone, this raises."""
    try:
        names = _listing(folder)
    except FileNotFoundError:
        if folder in _there and not os.path.isdir(os.path.dirname(folder)):
            raise
        return {}
    _there.add(folder)
    return names


def _inside(folder):
    """_listing() of a subfolder. One that cannot be read must not hide the others."""
    try:
        return _listing(folder)
    except OSError:
        return _listings.get(folder, (0, {}))[1]


def _kinds(name):
    """For which list a file fits by its name: "experts", "trunk", both or none."""
    name = name.lower()
    if not name.endswith(".safetensors"):
        return []
    rest = "lf_non_moe" in name                                       # LatentFlow's file with everything but the experts
    experts = (EXPERTS.search(name) or ENTROPACK.fullmatch(name)) and not PART.search(name) and not rest and not added(name)
    return [kind for kind, fits in (("experts", experts), ("trunk", "trunk" in name or rest)) if fits]


def _holds_model(folder):
    """True for a folder with the experts as our converter writes them, or a supported model in shards."""
    names = _inside(folder)
    if "planes.bin" in names and "index.json" in names:
        return True
    from .engine.latentflow import is_latentflow
    if any(name.startswith("lf_experts") for name in names) or INDEX in names:
        if is_latentflow(folder):
            return True
    if INDEX not in names:
        return False
    if _models.get(folder) is names:
        return True
    from .engine.entropack import is_entropack
    from .engine.one_size import is_one
    if not (is_entropack(folder) or is_one(folder)):                                         # a shard can finish without changing the folder's date
        return False
    _models[folder] = names
    return True


def _look(root, every):
    """{"experts": {name: path}, "trunk": ...} in one folder and its subfolders. every: open all of them, otherwise only those with a fitting name."""
    result = {"experts": {}, "trunk": {}}

    def look(names, below):
        for name, folder in sorted(names.items()):
            path = os.path.join(root, below, name)
            if not folder:
                for kind in _kinds(name):
                    result[kind][f"{below}/{name}" if below and every else os.path.join(below, name)] = path
            elif not name.startswith(".") and name != "loras" and (every or below or FOLDER.search(name.lower())):
                if _holds_model(path):
                    result["experts"][f"{below}/{name}" if below else name] = path
                if not below:
                    look(_inside(path), name)
    look(_top(root), "")
    return result


def _from_comfyui():
    """The same from ComfyUI's own list of models/diffusion_models, which goes through all levels and is remembered there."""
    import folder_paths
    names = folder_paths.get_filename_list("diffusion_models")
    if names != _fitting[0]:
        fits, folders = {"experts": [], "trunk": []}, {}
        for name in names:
            *above, file = name.replace("\\", "/").split("/")
            for kind in _kinds(file):
                fits[kind].append(name)
            if above and (file == "planes.bin" or file.lower().endswith(".safetensors")) and not any(a.startswith(".") for a in above):
                folders["/".join(above)] = None
        _fitting[:] = names, (fits, list(folders))
    fits, folders = _fitting[1]
    result = {kind: {name: path for name in some for path in [folder_paths.get_full_path("diffusion_models", name)] if path} for kind, some in fits.items()}
    for folder in folders:
        path = next((path for root in folder_paths.get_folder_paths("diffusion_models") for path in [os.path.join(root, *folder.split("/"))] if _holds_model(path)), None)
        if path:
            result["experts"][folder] = path
    return {**result, "names": names}


def _questions():
    """For _ask(): ComfyUI's list, models/magi2 and models/diffusion_models. The folders are asked themselves too, so that one dead drive does not hide the others."""
    import folder_paths
    folders = {**{str(Path(p)): False for p in folder_paths.get_folder_paths("diffusion_models")}, **{str(p): True for p in _roots()}}
    return {"ComfyUI's list of diffusion_models": _from_comfyui, **{folder: partial(_look, folder, every) for folder, every in sorted(folders.items(), key=lambda f: not f[1])},
            **anywhere.questions("experts", "trunk")}                # files that were added by their full path


def _plain(name):
    return name.replace("\\", "/")


def _found(kind):
    """Name -> path of the installed files, kind "experts" or "trunk": first those in models/diffusion_models, with their subfolders, then
    those in models/magi2. Files with the whole model come before the experts alone, whose 1-bit file stands for all three. Links work."""
    result = {}
    for answer in _ask(_questions()):
        for name, path in (answer or {}).get(kind, {}).items():
            result.setdefault(_plain(name), (name, Path(path)))      # on Windows, ComfyUI writes folder\file
    return dict(sorted(result.values(), key=lambda item: "1-2-4bit" not in item[0].lower()))


def _names(kind):
    return ([AUTO, *_found(kind)],)


def _fixed_weights(path):
    """True for a discovered fixed-weight model such as QTIP, W4A8 or ConvRot."""
    name = path.name.lower()
    return bool(re.search("qtip|w[3-6]a8|e8p", name) or ENTROPACK.fullmatch(name)) if name.endswith(".safetensors") else not (path / "planes.bin").is_file()


def _fault(name, path):
    """Why this model cannot run, or "". It is checked as before a clip, so an unfinished download is noticed too. Remembered until one of its files changes."""
    from .engine.partial import files as more
    from .engine.pieces import partners, read_index
    try:
        if not _fixed_weights(path) and "1-2-4bit" not in path.name.lower() and not _found("trunk"):
            raise FileNotFoundError(f"{TRUNK} is missing")
        files = sorted(e.path for e in os.scandir(path)) if path.is_dir() else [p for p in sorted({*partners(path), *more(path)}) if os.path.isfile(p)]
        stamp = [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in files]
        if _faults.get(path, (None,))[0] != stamp:
            try:
                read_index(_sources(name, path))
                _faults[path] = stamp, ""
            except ValueError as e:                                  # the file itself is wrong. Anything else can be over at the next try
                _faults[path] = stamp, str(e)
        why = _faults[path][1]
    except Exception as e:
        why = str(e) or repr(e)
    if why:
        log.info("auto leaves out %s: %s", name, why)
    return why


def why_not(kind, name, path):
    """For anywhere.add()."""
    return _fault(name, Path(path)) if kind == "experts" else ""


def _lacks_third(name, path):
    """True if these are our weights in separate files and the third, from 2 to 4 bits, is nowhere."""
    return path.is_file() and isinstance(files := _sources(name, path), list) and files[2] is None


def _reads(files, now=False):
    """GB/s that the SSD gives for these files, as people see it: tried for a few seconds, then remembered. now: also while a clip runs, which is for its own weights. 0: not known."""
    from .engine import settings as S
    index = dict(files=files, gb=0.)                                 # read in order, like all files with the same bits for every expert
    try:
        if not now and not S.speed_known(index):
            from .nodes_estimate import _running
            if _running():
                return 0.
        return S.shown(index, S.disk_speed(index))
    except Exception as e:                                           # it only helps to choose
        log.debug("The speed of %s could not be measured: %r", files, e)
        return 0.


def _best(found, reads=None):
    """(the name that auto takes, what 'Load Model' says about those it left out, or ""). This pack's models come first, followed by fixed-weight models in size order, but one with 4 bits or more before the smaller ones if the SSD is fast enough for it.
    Those that run since 2.9.0 come after them, and files with a part of the experts last: an old workflow keeps its model. Ours without the third file come after every complete model.
    reads: GB/s of the SSD, typed by the user. 0: tested if it isn't known. None: that too, but not while a clip runs."""
    from .engine.one_size import is_since_290
    def size(name):
        path = found[name]
        try:
            from .engine.latentflow import is_latentflow
            if is_latentflow(path):                                      # its planes lie deeper, and it is taken only if nothing else is there
                return float("inf")
            return sum(e.stat().st_size for e in os.scandir(path)) if path.is_dir() else path.stat().st_size
        except OSError:
            return float("inf")

    def order(name):
        path, big = found[name], size(name)
        if _since.get(path, (None,))[0] != big:                      # its headers are read once
            _since[path] = big, 2 if CUT.match(name) else is_since_290(path)
        return _since[path][1], big

    def finer(name, others):
        """The smallest one with 4 bits or more, if the SSD reads it in the time that 4 bits take at FAST GB/s. Otherwise `name`."""
        four, slow = download.FILES["w4a8"].size, ""
        for more in others:
            if order(more)[0] == 2 or not .9 * four <= size(more) < float("inf"):
                continue
            if more == name:
                break
            if _fault(more, found[more]):
                left.extend({more} - set(left))
                continue
            speed = reads or _reads([str(f) for f in (found[more].iterdir() if found[more].is_dir() else [found[more]])], reads is not None)
            if speed * four >= download.FAST * size(more):
                return more, ""
            slow = slow or (f"; left out: {more}, because the SSD reads only {speed:.1f} GB/s" if speed else "")
        return name, slow

    def told():
        return (f"; unfinished or not readable: {', '.join(left)}" if left else "") + (f"; left out: {two}, because {Path(partners(found[two])[2]).name} is not there" if two else "")

    from .engine.pieces import partners
    if len(found) < 2:
        return next(iter(found), None), ""
    left, two = [], None                                             # two: our weights without the third file, so at most 2 bits
    for fixed in (False, True):
        some = [name for name in found if _fixed_weights(found[name]) == fixed]
        some = sorted(some, key=order) if fixed else some
        for name in some:
            if two and size(name) == float("inf"):
                break
            if _fault(name, found[name]):
                left.append(name)
            elif fixed:
                name, slow = finer(name, some)
                return name, told() + slow
            elif not _lacks_third(name, found[name]):
                return name, told()
            else:
                two = two or name
    if two:                                                          # nothing complete is there
        two, name = None, two
        return name, told()
    return left[0], ""                                               # all are unfinished: the first one says what is wrong with it


ANY = 1e-9                                                           # for _best(), if it only matters that there is one: nothing is tested


def _files(experts, trunk, reads=None):
    """(paths of the three experts files, path of the trunk). In the file with the whole model, all four are the same. reads: see _best()."""
    paths = _path("experts", experts, reads)
    if trunk != AUTO:
        return paths, _path("trunk", trunk)
    if isinstance(paths, list) and paths[0] == paths[1]:
        return paths, paths[0]
    found = _found("trunk")
    return paths, _path("trunk", TRUNK if TRUNK in found or not found else next(iter(found)))


def _listed(name, found):
    """The entry of the list for a name from a workflow: also with the other system's slashes, or when the same file lies in another folder here. Or None."""
    leaf = _plain(name).rsplit("/", 1)[-1]
    return name if name in found else next((n for n in found if _plain(n) == _plain(name)), None) or next((n for n in found if _plain(n).rsplit("/", 1)[-1] == leaf), None)


def _instead(experts, reads=None):
    """The model that takes the place of one that is not installed, such as that of somebody else's workflow, or None: what auto would take, if it is complete."""
    found = _found("experts")
    if experts in (AUTO, None) or _listed(experts, found):
        return None
    name = _best(found, reads)[0]
    return name if name and not _fault(name, found[name]) else None


def _path(kind, name, reads=None):
    """Only what _found() lists: a name from a workflow file is never used as a path. For the experts, the paths of the three
    files, or three times the file with the whole model."""
    import folder_paths
    found = _found(kind)
    if kind == "experts" and name == AUTO:
        name = _best(found, reads)[0] or download.FILES["mix"].name        # what Download proposes
    name = _listed(name, found) or name
    if name not in found:
        folders = folder_paths.get_folder_paths("diffusion_models")      # the first may be the older name, models/unet
        where = next((p for p in folders if Path(p).name == "diffusion_models"), folders[0])
        others = ", with the two 2-bit files," if "experts_1bit" in name.lower() else ""
        late = "".join(f" {what} has not answered yet: if the file is there, try again in a moment." for what in _questions() if what in _asked)
        source = THEIRS if re.search("qtip|w4a8|entropack|lf_", name.lower()) else DOWNLOAD
        if kind == "experts" and _plain(name).rsplit("/", 1)[-1].lower() == CONVROT_NAME.lower():
            source = CONVROT_DOWNLOAD
        if found:
            raise FileNotFoundError(f"{name} was not found. Choose auto, or an installed file: {', '.join(found)}. Or download {name} from {source}{others} and put it in {where}, then refresh the page.{late}")
        raise FileNotFoundError(f"{name} was not found. {PRESS}download it{SIZES.get(name, '')} from {source}{others} and put it in {where}, then refresh the page.{late}")
    return _sources(name, found[name]) if kind == "experts" else found[name]


def _sources(name, path):
    """What the engine opens for the experts: a folder with planes.bin, the three files, or three times the file or folder with the whole model."""
    import folder_paths
    from .engine.entropack import is_entropack
    from .engine.files import SafeFile
    from .engine.one_size import is_older, is_one
    from .engine.pieces import is_whole, partners
    if is_entropack(path):
        return [str(path)] * 3
    if path.is_dir():
        from .engine.latentflow import is_latentflow
        return [str(path)] * 3 if is_one(path) or is_latentflow(path) else path
    try:
        from .engine.latentflow import is_latentflow
        if is_one(path) or is_older(path) or is_latentflow(path) or is_whole(SafeFile(path)):
            return [str(path)] * 3
    except Exception as e:                                           # also a file of a few bytes
        raise RuntimeError(f"{path} cannot be read as a safetensors file: {e}. Download it again.") from None
    result = [str(path)]
    for other in partners(path)[1:]:                                 # beside the first, or in any other folder that ComfyUI knows
        others = [n for n in (_ask(_questions())[0] or {}).get("names", ()) if Path(n).name == Path(other).name]
        result.append(other if Path(other).is_file() else folder_paths.get_full_path("diffusion_models", others[0]) if others else None)
    if result[1] is None:
        raise FileNotFoundError(f"{Path(partners(path)[1]).name} was not found: download it from {DOWNLOAD} and put it beside {name}.")
    return result


def _part(name, what):
    """A file of models/magi2 with a fixed name."""
    import folder_paths
    for root in [*_roots(), *map(Path, folder_paths.get_folder_paths("vae"))]:
        for file in SOUND_FILES if name == SOUND_FILES[0] else (name,):
            if (root / file).is_file():
                return root / file
    for path in anywhere.found("sound").values() if name == SOUND_FILES[0] else ():
        return Path(path)
    raise FileNotFoundError(f"{name} was not found: it {what}. {PRESS}download {download.link(download.FILES['sound'])} (0.6 GB) and save it as {_roots()[-1] / name}.")


WAN = download.link(download.FILES["vae"])


def _after(graph, node):
    """The nodes that get something from this one, directly or through others."""
    ways, seen = [str(node)], set()
    while ways:
        at = ways.pop()
        for other, it in graph.items():
            if other not in seen and any(isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == at for v in it.get("inputs", {}).values()):
                seen.add(other)
                ways.append(other)
    return seen


def look_ahead(graph, node):
    """Before a clip is computed: do the wires fit, and can our Decode behind this node work? ComfyUI drops an output whose file is missing, but still computes
    the clip for the others, such as the report. graph: the workflow, as ComfyUI's hidden PROMPT."""
    references_wire(graph, node)
    behind = [graph[at] for at in _after(graph or {}, node) if graph[at].get("class_type") == "MAGI2HomeDecode"]
    if not behind:
        return
    _part("ear_vae.pyt", "makes the sound")
    for link in (it["inputs"].get("vae") for it in behind):
        loader = graph.get(str(link[0]), {}) if isinstance(link, (list, tuple)) and len(link) == 2 else {}
        name = loader.get("inputs", {}).get("vae_name")
        if loader.get("class_type") != "VAELoader" or not isinstance(name, str):
            continue
        import folder_paths
        import nodes
        try:
            known = name in nodes.VAELoader.vae_list(nodes.VAELoader)
        except Exception:                                            # another ComfyUI: it says so itself, later
            continue
        if not known:
            where = folder_paths.get_folder_paths("vae")[0]
            raise FileNotFoundError(f"{name} was not found. {PRESS}download it (1.4 GB) from {WAN} and put it in {where}, then refresh the page. Without it, the finished clip could not be decoded."
                                    if Path(name.replace("\\", "/")).name == Path(WAN).name else
                                    f"{name} was not found. Choose another file in 'Load VAE': the clip needs {Path(WAN).name}. To get it, download it (1.4 GB) from {WAN} and put it in {where}, then refresh the page.")


def _texts():
    """The text encoder's files that fit, the one we use first."""
    import folder_paths
    listed, = _ask({"ComfyUI's list of text_encoders": lambda: folder_paths.get_filename_list("text_encoders")})
    from .engine.text_formats import SHARD
    more = _more_texts()                                                                           # a folder with parts is one entry, not one for each of its files
    names = [n for n in listed or () if "qwen3.5" in n.lower() and "27b" in n.lower() and n.endswith(".safetensors") and not SHARD.search(n) and _plain(n).rpartition("/")[0] + "/" not in more]
    return [*sorted(names, key=lambda n: ("w4a8" not in n.lower(), n)), *(n for n in more if n not in names)] or [QWEN]


def _more_texts():
    """name -> path of the text encoders that ComfyUI's list leaves out, GGUF and folders with parts, and of those that were added by their full path. Their header says what they are."""
    import folder_paths
    from .engine import text_formats

    more, = _ask({"The folder of the text encoders": lambda: text_formats.found([*folder_paths.get_folder_paths("text_encoders"), *map(str, _roots())])})
    return {**anywhere.found("text_encoders"), **(more or {})}


def _text_path(name):
    """The path of a text encoder in the list, or None. A workflow from the other system writes its folders with the other slash."""
    import folder_paths
    more = _more_texts()
    there = next((n for n in folder_paths.get_filename_list("text_encoders") if _plain(n) == _plain(name)), name)
    return folder_paths.get_full_path("text_encoders", there) or more.get(_listed(name, more) or name)


def _text_instead(name):
    """The installed text encoder that takes the place of one that is not installed, or None. The same file in another folder comes first."""
    import folder_paths
    known = {*(_plain(n) for n in folder_paths.get_filename_list("text_encoders")), *map(_plain, _more_texts())}
    if not isinstance(name, str) or _plain(name) in known:
        return None
    some = [n for n in _texts() if _plain(n) in known]
    return _listed(name, some) or next(iter(some), None)


def _places(kind):
    """Where a file of this kind may go, the usual place first."""
    import folder_paths
    some = [str(p) for p in folder_paths.get_folder_paths(kind)]
    output = str(getattr(folder_paths, "output_directory", None) or "-")                    # ComfyUI also looks at what its own nodes saved there
    return [p for p in some if Path(p).name not in ("unet", "clip") and not p.startswith(output)] or some                # their older names


def _drive_reads(folder):
    """GB/s of the drive of a folder, tried with the largest model that lies there already. None: there is none with 2 GB."""
    import folder_paths
    drive, best = download._disk(folder)[0], (2e9, "")
    for kind in ("diffusion_models", "checkpoints", "text_encoders"):
        for name in _ask({f"ComfyUI's list of {kind}": lambda kind=kind: folder_paths.get_filename_list(kind)})[0] or ():
            path = folder_paths.get_full_path(kind, name)
            with contextlib.suppress(OSError):
                at = os.stat(path or "")
                best = max(best, (at.st_size, path)) if at.st_dev == drive else best
    return _reads([best[1]]) if best[1] else None


def installed():
    """For engine/download.py. have: which kinds of files are there. broken: paths of files with empty parts. folders: where each kind may go, the usual place first. speed: GB/s of a folder's drive, or None."""
    import folder_paths

    def path(kind, name):
        return folder_paths.get_full_path(kind, name) or ""
    found, have, broken = _found("experts"), set(), set()
    for name, file in found.items():
        if not _fault(name, file):
            have.add("weights")
        elif "empty parts" in _faults.get(file, ("", ""))[1]:
            named = _faults[file][1].partition(" has empty parts")[0]       # of a model in three files, it can be the second one
            broken.add(named if os.path.isfile(named) else str(file))
    listed, = _ask({"ComfyUI's list of vae": lambda: folder_paths.get_filename_list("vae")})
    if any(download.whole(path("text_encoders", name), download.FILES["text"].size) for name in _texts()) or _more_texts():
        have.add("text")
    if any(download.whole(path("vae", name), download.FILES["vae"].size) for name in listed or () if re.search(r"wan.?2[._]2.*vae", Path(_plain(name)).name.lower())) or anywhere.found("vae"):
        have.add("vae")
    try:
        if download.whole(_part(SOUND_FILES[0], ""), download.FILES["sound"].size):
            have.add("sound")
    except FileNotFoundError:
        pass
    loras = _loras()                                                 # also those in models/magi2/loras, which ComfyUI doesn't know
    if any(Path(_plain(name)).name == download.FILES["lora"].name and download.whole(loras.get(name) or "", download.FILES["lora"].size) for name in loras):
        have.add("lora")
    from .engine.preview import tiny_decoder
    if tiny_decoder():
        have.add("preview")
    return dict(have=have, broken=broken, folders={**{kind: _places(kind) for kind in ("diffusion_models", "text_encoders", "vae", "loras", "vae_approx")}, "magi2": [str(p) for p in reversed(_roots())]}, speed=_drive_reads)


def listed(kind):
    """For anywhere.add(): name -> path, or None, of the list in which a file of this kind stands."""
    import folder_paths
    folder = anywhere.KINDS[kind][1]
    if kind in ("experts", "trunk"):
        return _found(kind)
    try:
        return {name: folder_paths.get_full_path(folder, name) for name in folder_paths.get_filename_list(folder)} if folder else {}
    except KeyError:                                                 # an older ComfyUI without this folder
        return {}


DIRECT_BYTES = 2_000_000_000                     # text encoder (~1 GB) or audio VAE, outside load_models_gpu
SEES_BYTES = 5_000_000_000                       # the text encoder when it looks at pictures and videos


def _empty_card(direct=DIRECT_BYTES):
    """Moves ComfyUI's models off the card. direct: what is needed there outside of ComfyUI's memory manager."""
    import gc
    from comfy import model_management as mm
    from .engine.give_back import make_room, our_unload
    mm.throw_exception_if_processing_interrupted()
    with our_unload():
        mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    if direct:
        make_room(mm, direct, mm.get_torch_device())
    return mm


def encode_prompts(text_encoder, prompts, node_id=None, references=None, keep=True, convert="off", clip=None):
    """[tokens, 5120] of every prompt. All go through the text encoder in one pass, each with the same references. keep: those that were encoded before come from the disk, see engine/kept_texts.py. convert: engine/labels.py. clip: from ComfyUI's Load CLIP, instead of the file."""
    import folder_paths
    from comfy.utils import ProgressBar
    from .engine import kept_texts, labels, long_times, report, references as R
    from .engine.text import IMAGE, _size, encode, encode_clip
    from .engine.settings import changed, not_tested, note
    from .engine.take import written
    start, bundle = time.time(), R.Bundle() if references is None else R.bundle(references)
    groups = bundle.groups
    R.check(groups)
    prompts = [long_times.told(p, getattr(p, "seconds", None)) for p in prompts]                   # a clip over 30 s in one go
    for latest in dict.fromkeys(latest for _, latest in prompts if latest):
        note(long_times.line(latest))
    prompts = [p.encode("utf-16", "surrogatepass").decode("utf-16", "replace") if isinstance(p, str) else p for p, _ in prompts]    # half an emoji, from a text that was cut, would stop the tokenizer
    missing = dict.fromkeys(name for p in prompts if isinstance(p, str) for name in labels.lost(p, [g.kind for g in groups], bundle.shown))
    if missing:
        not_tested(f"The prompt names {', '.join(missing)}, but nothing is connected there." + ("" if groups else " Pictures, videos and sounds go into 'references' of 'MAGI-2 Home Text Encode'."))
    known = (lambda p: R.translated(labels.names(p), bundle, labels.OWN_REF)) if convert == "auto" and groups else lambda p: R.translated(p, bundle)
    prompts = [known(written(p, bundle)) if isinstance(p, str) else p for p in prompts]      # a list: tokens
    smaller = [f"ref_{i} at {w} x {h} instead of {g.image.shape[1]} x {g.image.shape[0]}" for i, g in zip(bundle.numbers(), groups) if g.kind == "image" for w, h in [_size(1, g.image.shape[1], g.image.shape[0], *IMAGE)]
               if w * h < .9 * g.image.shape[0] * g.image.shape[1]]                 # not for the few pixels of rounding
    if smaller:
        _say(node_id)(f"Reference pictures: {sum(g.kind == 'image' for g in groups)}. The text encoder sees {', '.join(smaller)}.")
    from comfy import model_management as mm
    from .engine.official import Clip
    other = _text_instead(text_encoder) if clip is None and _text_path(text_encoder) is None else None
    if other:
        if _plain(other).rsplit("/", 1)[-1] != _plain(text_encoder).rsplit("/", 1)[-1]:
            changed(f"Text encoder: {other}, because {text_encoder} is not installed.")
        text_encoder = other
    ours = isinstance(clip, Clip)                                                                  # the clip of our own loader for ComfyUI's samplers
    path, bar = clip.path if ours else _text_path(text_encoder), ProgressBar(1, node_id=node_id)
    if clip is not None and not ours:
        try:
            texts = encode_clip(clip, prompts, mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total), groups)
            report.parts["text_seconds"] = None
            return texts
        finally:
            mm.soft_empty_cache()
    if path is None:
        raise FileNotFoundError(f"The text encoder {text_encoder} was not found. Choose another one, or refresh the page.")

    def make(some):
        from .engine.give_back import with_room
        _empty_card(SEES_BYTES if any(g.kind != "audio" for g in groups) else DIRECT_BYTES)
        return with_room(mm.get_torch_device(), lambda: encode(path, some, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total), groups))
    try:
        texts, made = kept_texts.encode(make, path, prompts, groups, mm.get_torch_device(), keep)
        report.parts["text_seconds"] = time.time() - start if made == len(prompts) else None       # the time estimate learns from it
        if not made:
            bar.update_absolute(1, 1)
            log.info("Text: kept from an earlier run")
        return texts
    finally:
        mm.soft_empty_cache()


def conditioning(texts, **more):
    """[tokens, 5120] of every prompt -> one CONDITIONING. A batch of clips takes them in turn."""
    return [[texts[0][None].float(), {**({TEXTS: texts} if len(texts) > 1 else {}), **more}]]


def _embeddings(text):
    """What _embedding() gives, for every prompt in it."""
    if isinstance(text, dict):
        return list(text.get("texts") or [text["text"]])
    if isinstance(text, (list, tuple)) and len(text) == 1:
        return list(text[0][1].get(TEXTS) or text[0][0])
    return [_embedding(text)]


def _embedding(text):
    """[tokens, 5120] from ComfyUI's CONDITIONING, or from the text nodes of ComfyUI-MAGI2Wrapper (a tensor) and MAGI-2-ComfyUI (a dict)."""
    from .engine.settings import changed
    first = lambda n: changed(f"{n} prompts came in for one clip, and the first one is used. For a clip of each, connect 'MAGI-2 Home Text Encode' to a sampler for several clips.")
    if isinstance(text, dict):
        if len(text.get("texts") or ()) > 1:
            first(len(text["texts"]))
        return text["text"]
    if isinstance(text, (list, tuple)):
        if not text:
            raise ValueError("There is no prompt. Connect 'MAGI-2 Home Text Encode'.")
        several = text[0][1].get(TEXTS) or ()
        if len(text) != 1 or len(text[0][0]) != 1 or len(several) > 1:
            first(len(several) or max(len(text), len(text[0][0])))
        return several[0] if len(several) else text[0][0][0]
    return text


def _say(node_id):
    """Writes a line into the log and under the node."""
    def say(line):
        log.info(line)
        try:
            from server import PromptServer
            PromptServer.instance.send_progress_text(line, node_id)
        except Exception:                                            # only a message under the node
            pass
    return say


def _is_picture(frame):
    return frame is not None and len(frame.shape) == 4 and frame.shape[-1] in (1, 2, 3, 4) and not (frame.shape[0] == 48 and frame.shape[1] == 1)


def _samples(samples):
    """A list with (video [48, T, h, w] normalised, sound [tokens, 64], fps, path of the sound's statistics) of every clip, also from a LATENT. One without sound, such as a picture made with ComfyUI's own latent, has 0 tokens of it."""
    if not isinstance(samples, dict) or is_theirs(samples):
        return clips(samples)
    from .engine.official import samples_of
    return samples_of(samples)


SEED = "Another number gives another clip. The same number and settings give the same clip again, with the same card and version of these nodes."
NEEDS_VAE = "A picture in first_frame or last_frame needs a VAE: add 'Load VAE', choose wan2.2_vae.safetensors and connect it to vae."
WRONG_VAE = "This VAE does not fit MAGI-2. In 'Load VAE', choose wan2.2_vae.safetensors."


def _whole_size(size):
    """The settings of a sampler, with a width and height that the model can make."""
    asked = size["width"], size["height"]
    w, h = (max(16, n // 16 * 16) for n in asked)
    if (w, h) != asked:
        from .engine.settings import changed
        changed(f"The clip is {w} x {h}, not {asked[0]} x {asked[1]}: width and height must be multiples of 16.")
    return {**size, "width": w, "height": h}


class MAGI2HomeLoadModel:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For a sampler, or a node in between, such as 'MAGI-2 Home Load LoRA'.",)
    FUNCTION = "load"
    DESCRIPTION = "Chooses the MAGI-2 weights, and how much RAM and card memory they may use. If files are missing, press Download."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts": (*_names("experts"), {"default": AUTO, "display_name": "model", "tooltip": f"The weights of MAGI-2. auto: the file made for these nodes, otherwise the smallest one installed. If the SSD reads 7 GB/s or more, auto prefers a file with 4 bits or more. Smaller files are read faster, larger ones are more precise. Weights in several files: choose the 1-bit file, or the folder of {CONVROT_NAME} or lf_progressive."}),
            "trunk": (*_names("trunk"), {"default": AUTO, "advanced": True, "tooltip": "The 4% of the model that every step uses in full. auto finds it. Only choose a file for weights that come without it."}),
            "ram_gb": ("INT", {"display_name": "ram_gb (0: auto)", "default": 0, "min": 0, "max": 10000, "tooltip": "GB of RAM that hold weights, so that less is read from the SSD. More is faster. 0: chosen for the clip, within max_ram_gb. To limit the RAM, use max_ram_gb: it counts everything."}),
            "trunk_layers": ("INT", {"display_name": "trunk_layers (-1: auto)", "default": -1, "min": -1, "max": 40, "advanced": True, "tooltip": "How many of the trunk's 40 layers stay on the card; the others wait in RAM. Fewer: room for larger clips, slower steps. -1: as many as fit."}),
        }, "optional": {
            "card_gb": ("FLOAT", {"display_name": "card_gb (-1: auto)", "default": -1.0, "min": -1.0, "max": 10000.0, "step": 0.5, "advanced": True, "tooltip": "GB of the card for weights that stay there. More is faster, too much can stop the clip with an error. -1: what is left beside everything else."}),
            "ssd_gb_s": ("FLOAT", {"display_name": "ssd_gb_s (0: auto)", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "advanced": True, "tooltip": "How fast the SSD reads, in GB/s. Only used to plan the clip. 0: measured once, in a few seconds."}),
            "read_ahead": (["auto", "on", "off"], {"default": "auto", "advanced": True, "tooltip": "Start reading the weights while the prompt is encoded, so the first step begins sooner. auto: only if the RAM is enough for both. on with little RAM makes the start slower."}),
            "retries": ("INT", {"default": 3, "min": 0, "max": 100, "advanced": True, "tooltip": "If the card's memory runs out, the clip goes on by itself, with 2.5 GB less for weights. This is how many times it may do so. Finished steps are kept."}),
            "unload_models": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Moves ComfyUI's other models off the card before the clip, which makes room. Off: they stay and need no reloading."}),
            "self_test": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Checks once that the card computes correctly, and again after a new driver, card, PyTorch or version of these nodes. Up to 30 s."}),
            "keep_timings": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Remembers size, settings and times of each clip, so the time estimate gets better. No prompt, no file names; it stays on this PC, in user/magi2_home/runs.jsonl."}),
            "keep_free_gb": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10000.0, "step": 0.25, "advanced": True, "tooltip": "GB of the card that stay free for the screen and other programs. Raise it if a clip stops because the card's memory ran out. More is a little slower."}),
            "min_bits": (["auto", "1", "2", "4"], {"default": "auto", "advanced": True, "tooltip": "The fewest bits per weight that any part of the model may get. Higher: cleaner details, slower. auto: 1, or 2 with a LoRA and fewer than 10 steps. "
                                                                                     "Only for weights with 1, 2 and 4 bits."}),
            "piece_tokens": ("INT", {"display_name": "piece_tokens (0: auto)", "default": 0, "min": -1, "max": 10000000, "advanced": True, "tooltip": "How much of the clip the card computes at once, in tokens: 5 s at 896 x 512 has about 30,000. Smaller needs less of the card and takes longer; the clip stays the same. 0: the whole clip if it fits, otherwise pieces. -1: always the whole clip."}),
            "waiting_tokens": ("INT", {"display_name": "waiting_tokens (-1: auto)", "default": -1, "min": -1, "max": 10000000, "advanced": True, "tooltip": "Only used with piece_tokens above 0. While the card computes one piece of the clip, the others can wait in RAM: this is how many tokens may do so, 49 KB each. More frees more of the card and takes longer. -1: as many as needed."}),
            "trunk_from_ssd": (["auto", "off", "more"], {"default": "auto", "advanced": True, "tooltip": "For PCs with little RAM. auto: layers that fit neither on the card nor in RAM are read from the SSD in every step, which is slower; the clip stays the same. For QTIP Mix, 4-bit and EntroPack, this writes about 19 GB to ComfyUI's user folder once. off: they go into RAM, and if that is full, ComfyUI may close. more: Experimental, for PCs with 16 GB of RAM. It needs less RAM."}),
            "keep_ram": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Keeps the weights in RAM and on the card, so the next clip starts sooner. Off: other programs get both back after every clip. ComfyUI's 'Unload Models' does that too."}),
            "resume": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "After a cancel, a crash or a restart, the next Run with the same settings and seed goes on after the last finished step. The step is kept in magi2_home/resume in ComfyUI's user folder until the clip is done, at most a week."}),
            "max_ram_gb": ("INT", {"display_name": "max_ram_gb (0: all)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "GB of RAM that ComfyUI may use in all: weights, clip and finished pictures. The nodes divide it by themselves. 0: all that is free, which is right for most PCs. Set it if the mouse jumps or other programs get slow."}),
            "keep_experts": (["all", "half", "auto", "75%", "50%"], {"default": "all", "display_name": "experts", "advanced": True, "tooltip": "Experimental. Fewer experts are faster on a PC that waits for its SSD, but details can suffer. For single shots. In stories with several shots, cuts can blur. Clips that go on from another one can get light dots with 50%: take 75% or more there. half: every step reads the half that it needs most. auto: the same, but the first two steps read all. 75%, 50%: also with the smaller download."}),
            "top_k": (["8", "7", "6"], {"default": "8", "display_name": "experts_per_token", "advanced": True, "tooltip": "Experimental. How many experts compute each part of the clip. 8: as the model was trained. With 7 or 6, the card has less to do in every step, but the clip changes and details can suffer."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, experts):                               # ComfyUI repeats the message for every argument named here
        from comfy import model_management as mm
        from .engine.settings import SetupError, check_card
        try:
            check_card(mm.get_torch_device())                        # first: nobody should download so much for a PC that cannot run it
        except SetupError as e:
            return str(e)
        try:
            if experts is not None:                                  # None: a wire
                _files(_instead(experts, ANY) or experts, AUTO, ANY)
        except (RuntimeError, FileNotFoundError) as e:
            return str(e)
        return True

    @classmethod
    def IS_CHANGED(cls, experts=None, trunk=AUTO, **settings):
        """ComfyUI keeps what load() gave. With auto, a new or deleted file can change it. Only a checksum: ComfyUI saves this value in every clip, and a path often holds the user's name."""
        try:
            reads = settings.get("ssd_gb_s") or 0
            other = _instead(experts, reads)
            return f"{hash(str(_files(other or experts, AUTO if other else trunk, reads))) & (1 << 64) - 1:016x}" if experts and (other or AUTO in (experts, trunk)) else ""
        except (RuntimeError, FileNotFoundError):                    # load() says it
            return ""

    def load(self, experts, trunk, ram_gb, trunk_layers, card_gb=-1., ssd_gb_s=0., read_ahead="auto", retries=3, unload_models=True, self_test=True, keep_timings=True, keep_free_gb=1., min_bits="auto",
             piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto", keep_ram=True, resume=True, max_ram_gb=0, keep_experts="all", top_k="8"):
        from .engine.settings import by_hand
        other = _instead(experts, ssd_gb_s)
        if other:
            from .engine.settings import changed
            changed(f"Model: {other}, because {experts} is not installed. The same seed gives another clip with it.")
            experts, trunk = other, AUTO
        name, others = _best(_found("experts"), ssd_gb_s) if experts == AUTO else (experts, "")
        weights = f"Model file: {name}" + (f" (chosen by auto{others})" if experts == AUTO else "")
        experts, trunk = _files(name or AUTO, trunk)
        return (dict(experts=experts, trunk=trunk, weights=weights, ram_gb=ram_gb or None, trunk_layers=None if trunk_layers < 0 else trunk_layers, card_gb=None if card_gb < 0 else card_gb,
                     ssd_gb_s=ssd_gb_s or None, options=dict(read_ahead=read_ahead, retries=retries, keep_free_gb=keep_free_gb, resume=resume, keep_experts=keep_experts, top_k=int(top_k), **by_hand(piece_tokens, waiting_tokens, trunk_from_ssd)), unload_models=unload_models, self_test=self_test, keep_timings=keep_timings, keep_ram=keep_ram,
                     min_bits=None if min_bits == "auto" else int(min_bits), **({"max_ram_gb": max_ram_gb} if max_ram_gb else {})),)


def _no_lora(name):
    known = next((f for f in download.LORAS.values() if f.name == Path(_plain(name)).name), None)
    return (f"{known.name} is missing. Press Download in 'MAGI-2 Home Load LoRA', or put it in models/loras yourself: {download.link(known)}" if known
            else f"The LoRA {name} was not found. Put it in models/loras or models/magi2/loras and refresh the page, or choose another one.")


class _Loras(dict):
    """Name -> path. For the files of ComfyUI's list, ComfyUI is asked for the path only when it is needed: thousands of them on a network drive would take long."""
    def get(self, name, default=None):
        import folder_paths
        return folder_paths.get_full_path("loras", name) or default if name in self and self[name] is None else super().get(name, default)


def _all_loras(folder):
    """The LoRAs in a folder, on all levels. Links to folders are not followed."""
    result = []

    def look(names, below):
        for name, is_folder in sorted(names.items()):
            if is_folder == "folder":
                look(_inside(os.path.join(folder, below, name)), os.path.join(below, name))
            elif not is_folder and name.lower().endswith(".safetensors"):
                result.append(os.path.join(below, name))
    look(_top(folder), "")
    return result


def _loras():
    """The files in models/loras, then those in models/magi2/loras."""
    import folder_paths
    folders = [str(root / "loras") for root in _roots()]
    listed, *own = _ask({"ComfyUI's list of loras": lambda: folder_paths.get_filename_list("loras"), **{folder: partial(_all_loras, folder) for folder in folders}})
    result = _Loras.fromkeys(listed or ())
    for folder, names in zip(folders, own):
        for name in names or ():
            result.setdefault(os.path.join("magi2", name), os.path.join(folder, name))
    return result


def _missing_loras(values):
    """For engine/download.py: which of the chosen LoRAs have to come."""
    paths, chosen, lost, cut = _loras(), {Path(_plain(v)).name for v in values}, [], {}
    for key, f in download.LORAS.items():
        there = [paths.get(name) or "" for name in paths if Path(_plain(name)).name == f.name] if f.name in chosen else []
        if f.name in chosen and not any(download.whole(path, f.size) for path in there):
            lost.append(key)
            cut.update({key: os.path.dirname(path) for path in there if path})              # it is cut off: the new one takes its place
    return dict(one=[], others=lost, folders={"loras": _places("loras")}, cut=cut)


download.finders["lora"] = _missing_loras


def _with_lora(loras, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000, sound_strength="same", start_percent=0., end_percent=1.):
    """The list of LoRAs with one more. A file with several sets gives one entry for each."""
    from .engine.lora import check, specs_of
    path = _loras().get(lora_name)
    if path is None:
        raise FileNotFoundError(_no_lora(lora_name))
    check(path)
    steps = dict(first=int(first_step)) if first_step > 1 else {}
    if last_step < 10000:
        steps["last"] = int(last_step)
    return [*loras, *specs_of(path, strength_model, sound_strength, skip_layers, float(start_percent), float(end_percent), **steps)]


WITH, BESIDE, AFTER = SOUND_WHEN = ["with the picture", "beside the picture", "after the picture"]


def _own_sound(loras, lora_name, strength_model, skip_layers, first_step, last_step, sound_strength, start_percent, end_percent):
    """'beside the picture': a second sound gets what the LoRA does to the sound, see engine/second_sound.py. Returns the list with that, and the sound_strength that is left for the first one."""
    from .engine.lora import sound_number
    own = sound_number(sound_strength)
    return [*loras, *(dict(s, beside=True) for s in _with_lora((), lora_name, 0., skip_layers, first_step, last_step, str(strength_model if own is None else own), start_percent, end_percent))], "0"


class MAGI2HomeLoadLoRA:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', 'MAGI-2 Home for KSampler' or another LoRA.",)
    FUNCTION = "load"
    DESCRIPTION = "Adds a LoRA made for MAGI-2. Connect several in a row to combine them."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "lora_name": (list(_loras()), {"tooltip": "A LoRA made for MAGI-2, from models/loras or models/magi2/loras."}),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "How strongly the LoRA changes the clip. Lower it if the picture gets harsh. 0 switches it off. Costs no time."}),
        }, "optional": {
            "skip_layers": ("STRING", {"advanced": True, "default": "", "tooltip": "Layers, 0 to 39, that the LoRA leaves unchanged, such as 0,1 or 0-1,38-39. 38:0.5 gives layer 38 half of the strength. "
                                       "auto: 0 and 1 for Alissonerdx's DMD2 v3 and v4, which gives a cleaner picture, none for other files. Empty: none."}),
            "first_step": ("INT", {"advanced": True, "default": 1, "min": 1, "max": 10000, "tooltip": "The LoRA works from this step on; the steps before run without it. 1: from the start. Higher: movements and hard cuts stay closer to the model without the LoRA. "
                                   "With the scheduler 'simple', the steps before it are as small as in a clip of 16 steps, and the others share the rest. If a LoRA for few steps already works there, all steps keep their size. Costs no time."}),
            "last_step": ("INT", {"display_name": "last_step (10000: end)", "advanced": True, "default": 10000, "min": 1, "max": 10000, "tooltip": "The LoRA works up to this step. The steps after it run without it. 10000: to the end."}),
            "sound_strength": ("STRING", {"advanced": True, "default": "same", "tooltip": "How strongly the LoRA changes the sound: voices, noises, music. same: as strength_model. "
                                          "Or a number of its own: to soften only the picture, lower strength_model and write here the number it had before."}),
            "start_percent": ("FLOAT", {"advanced": True, "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Where in the steps the LoRA begins, for any number of steps. 0: at the first step. 0.75: at step 4 of 4, or 7 of 8. The steps keep their length, unlike with first_step."}),
            "end_percent": ("FLOAT", {"advanced": True, "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Where in the steps the LoRA ends. 1: after the last one. 0.75: after step 3 of 4, or 6 of 8. For two LoRAs in turn, give the second one this number as start_percent."}),
            "sound_when": (SOUND_WHEN, {"advanced": True, "default": WITH, "tooltip": "For a LoRA of the sound, with strength_model 0. beside the picture: only the sound changes, and the picture stays exactly as it is without the LoRA. Almost no extra time. after the picture: the same picture too, but four more steps make the sound anew. 5 s at 896 x 512 took 30 s longer (RTX 5090). Experimental."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name, skip_layers="", sound_strength="same"):
        from .engine.lora import layer_shares, sound_number
        try:                                                         # None: a wire
            layer_shares(skip_layers or "")
            sound_number("same" if sound_strength is None else sound_strength)
        except ValueError as e:
            return str(e)
        return lora_name is None or lora_name in _loras() or _no_lora(lora_name)

    def load(self, model, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000, sound_strength="same", start_percent=0., end_percent=1., sound_when=WITH):
        if sound_when == AFTER:
            from .engine.lora import sound_number
            at_end = sound_number(sound_strength)
            at_end, sound_strength = strength_model if at_end is None else at_end, "0"
            if at_end:                                               # the sound's own steps, see engine/sound_steps.py. Several such LoRAs share them
                options = model.get("options") or {}
                wish = options.get("sound_again") or {}
                model = dict(model, options={**options, "sound_again": {**wish, "loras": _with_lora(wish.get("loras", ()), lora_name, 0., skip_layers, sound_strength=str(at_end))}})
        loras = model.get("loras", ())
        if sound_when == BESIDE:
            loras, sound_strength = _own_sound(loras, lora_name, strength_model, skip_layers, first_step, last_step, sound_strength, start_percent, end_percent)
        return (dict(model, loras=_with_lora(loras, lora_name, strength_model, skip_layers, first_step, last_step, sound_strength, start_percent, end_percent)),)


CLIP_WIRE = "Another Qwen3.5-27B, opened by ComfyUI's 'Load CLIP', also with a LoRA. It takes the place of text_encoder. ComfyUI keeps up to 18 GB of it in RAM. Without this wire, one layer at a time is read."


class MAGI2HomeTextEncode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = (TEXT_TYPES,)
    RETURN_NAMES = ("text",)
    OUTPUT_TOOLTIPS = ("The encoded prompt, for 'positive' of a sampler. It also fits the samplers of other MAGI-2 packs.",)
    FUNCTION = "encode"
    DESCRIPTION = "Write your prompt here. The text encoder Qwen3.5-27B turns it into what MAGI-2 reads, with about 1 GB of the card and almost no RAM."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (_texts(), {"tooltip": "Qwen3.5-27B, which reads the prompt for MAGI-2. From models/text_encoders or models/magi2: one file (ComfyUI's W4A8, GGUF) or the folder with its parts (BF16, FP8, AWQ, GPTQ)."}),
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip": "What happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks. References are called ref_1, ref_2, or @Image1, @Video1, @Audio1. 'MAGI-2 Home Prompt' helps you write it."}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "The pictures, videos and sounds that the prompt names. Connect them to 'MAGI-2 Home Encode References' too."}),
            "keep": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Keep the encoded prompt, and the encoded pictures, videos and sounds of the workflow, in magi2_home in ComfyUI's user folder: after a restart they are there at once. At most 1.3 GB in all. Your words are not stored, but a picture can be made again from its file, so pictures, videos and sounds go after 7 days unused. off: nothing of this workflow is kept."}),
            "clip": ("CLIP", {"tooltip": CLIP_WIRE}),
            "convert": (list(CONVERT), {"default": "auto", "advanced": True, "tooltip": CONVERT_TOOLTIP}),
            "negative": ("STRING", {"default": "", "tooltip": "Experimental. What the picture should not show, such as: text, logo, subtitles. Works with cfg 1 and with a LoRA for 8 steps. Empty: off."}),
            "negative_strength": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 20.0, "step": 0.1, "round": 0.01, "advanced": True, "tooltip": "How strongly the picture is pushed away from negative. Higher: the thing appears less. Lower it if colors or shapes suffer. 0: off."}),
            "negative_from": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.7, "step": 0.05, "round": 0.0001, "advanced": True, "tooltip": "The part of the steps before negative acts. If the thing still appears, set 0: from the first step. That can change the whole scene."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder, clip=False):
        import folder_paths
        if clip is False and _text_path(text_encoder) is None and _text_instead(text_encoder) is None:                       # ComfyUI gives None for a connected wire
            return f"{text_encoder} was not found. {PRESS}download it{SIZES.get(text_encoder, '')} from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI and put it in {folder_paths.get_folder_paths('text_encoders')[0]}, then refresh the page."
        return True

    def encode(self, text_encoder, prompt, references=None, node_id=None, keep=True, convert="off", clip=None, negative="", negative_strength=2.5, negative_from=None):       # convert off: a workflow from before 2.9.0. negative_from None: from 2.9.1
        prompts = getattr(prompt, "several", None) or [prompt]       # 'Scenes' sends one for each still
        prompts = [rendered(p) for p in prompts] if convert == "auto" else prompts
        if negative.strip() and negative_strength:
            from .engine.against import KEY, Choice
            *texts, away = encode_prompts(text_encoder, [*prompts, negative], node_id, references, keep, convert, clip)
            return (Text.of(conditioning(texts, **{KEY: tuple(Choice(away, text, negative_strength, negative_from) for text in texts)}), prompts),)
        return (Text.of(conditioning(encode_prompts(text_encoder, prompts, node_id, references, keep, convert, clip)), prompts),)


class MAGI2HomeSampler:
    DEPRECATED = True                                                # hidden in the search, but saved workflows keep working. Its successors are in engine/official.py
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT", "MAGI2_SAMPLES", "STRING")
    RETURN_NAMES = ("latent", "samples", "report")
    OUTPUT_TOOLTIPS = ("The video alone, for ComfyUI's own latent nodes and 'VAE Decode' with the Wan 2.2 VAE.", "Video and sound, for 'MAGI-2 Home Decode'.",
                       "What every step read and how long it took, what was chosen automatically, and which setting changes it. Connect 'Preview as Text'.")
    FUNCTION = "sample"
    DESCRIPTION = "The sampler of version 1, for workflows saved with it. For new ones, use 'MAGI-2 Home Empty Latent' and 'MAGI-2 Home Sampler'."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "text": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", {"lazy": True}),       # see check_lazy_status
            "width": ("INT", {"default": 896, "min": 16, "max": 16384, "step": 16, "tooltip": "In pixels, in steps of 16. 896 x 512 is a good start. Larger: more detail, more time and more of the card's memory."}),
            "height": ("INT", {"default": 512, "min": 16, "max": 16384, "step": 16}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 3600.0, "step": 0.1, "tooltip": "Length of the clip, rounded up to what the model can make. Longer: more time and more of the card's memory. 0: one still picture, without sound."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 0.01, "max": 1000.0, "step": 0.05, "round": 0.001, "tooltip": "Frames per second. The model was made for 12.5 and 25. 25 moves more smoothly and takes longer."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 10000, "tooltip": "More steps: cleaner picture and movements, and proportionally more time. 16 is what the model is made for; 8 with a LoRA for few steps. Not used if sigmas is connected."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": SEED}),
            "quality": (["fast", "balanced", "best", "full"], {"default": "balanced", "tooltip": "How many bits per weight the model uses. More: cleaner details, slower. fast: 1.4. "
                                                                                        "balanced: 1.58. best: 2.25, reads 40% more from the SSD. full: 4 in every step, reads 2.5 times as much. Weights with fixed bits, such as QTIP, stay as they are."}),
            "bits": ("STRING", {"default": "auto", "advanced": True, "tooltip": "Your own precision instead of quality: a number from 1 to 4, or a plan for all steps such as 1*1+2.25*15. More: cleaner and slower. auto: as quality says. "
                                                                       "rise: more than quality where the SSD is fast enough; the same seed then gives another clip on another PC."}),
            "video_shift": ("FLOAT", {"default": 7.0, "min": 0.01, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "Higher: more of the steps go into composition and movement, fewer into fine detail. Costs no time."}),
            "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "For the sound. Higher: more of the steps go into what one hears and when, fewer into fine detail. Costs no time."}),
        }, "optional": {
            "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture, cropped to the clip's shape."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame is a picture."}),
            "sigmas": ("SIGMAS", {"tooltip": "Your own noise levels, from 1 to 0, one more than steps. Replaces steps and video_shift."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.session, self.keep_ram = None, True                     # the session holds the RAM share between two clips

    def _begin(self, model, seconds, fps, steps, bits, video_shift, audio_shift, node_id, sigmas=None, levels=None, **size):
        """Frees the card. Returns the session and its settings. levels: noise levels of video and sound, instead of steps, shifts and sigmas."""
        from comfy import model_management as mm
        from dataclasses import replace
        from .engine import settings as S
        from .engine.layout import SHIFT
        from .engine.steps import schedule
        from .engine.when import short_steps

        fps, short = float(fps), short_steps(model.get("loras"))
        try:
            levels = levels or schedule(steps, video_shift, audio_shift, None if sigmas is None else sigmas.flatten().tolist(), short)
        except ValueError as e:
            raise S.SetupError(f"{e} For others, use ComfyUI's 'SamplerCustomAdvanced' with 'MAGI-2 Home for KSampler'.") from None
        bits = S.fixed_bits(bits, len(levels[0]) - 1, levels[0][0])
        device = mm.get_torch_device()
        S.check_card(device)
        S.name_card(device)
        if S.few_bits(bits):
            S.not_tested(S.few_bits(bits))
        try:
            from .engine.session import Session
        except ImportError as e:
            from .engine.system import CHECK, WINDOWS
            raise RuntimeError(f"A part of PyTorch is missing: {e}. Install PyTorch with CUDA 12.8 or newer in ComfyUI's Python." + (f"\n{CHECK}" if WINDOWS else "")) from e
        model = dict(model)
        self.keep_timings, _ = model.pop("keep_timings", True), model.pop("small", None)          # small: the caller makes it, see engine/small.py
        self.keep_ram &= model.pop("keep_ram", True)                 # several generations share the RAM: one that is off is enough
        S.max_ram = model.pop("max_ram_gb", None)                    # until the next clip begins: also for decoding
        weights = model.pop("weights", None)                         # for the log and the report, once per run
        if weights and S.note(weights, lambda *a: None):
            log.info(weights)
        if model.pop("unload_models", True):
            _empty_card(direct=False)

        say = _say(node_id)
        import folder_paths
        from .engine import selftest
        S.speeds_file = str(Path(folder_paths.get_user_directory()) / "magi2_home" / "ssd.json")
        test = model.pop("self_test", True)
        if test:
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest.json"), say)
        if test and any(l["strength"] for l in model.get("loras", ())):       # it takes another way through the kernels
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest_lora.json"), say, lora=True)
        options = model.get("options") or {}
        if options.get("attention") is not None and options["attention"].missing:
            S.changed(f"Attention: full instead of {options['attention'].method}. {options['attention'].missing}")
            model["options"] = options = {**options, "attention": None}
        if options.get("attention") is not None:                     # it follows the clip's own noise schedule
            ours = short and max(abs(a - b) for a, b in zip(levels[0], schedule(len(levels[0]) - 1, video_shift, audio_shift, short=short)[0])) < 1e-6
            own = dict(shift=SHIFT if sigmas is not None else float(video_shift), lora=any(l["strength"] and not l.get("beside") for l in model.get("loras", ())), short=short if ours else 0)
            model["options"] = {**options, "attention": replace(options["attention"], **own)}
        self.session = self.session or Session()
        self.session.keep_ram = self.keep_ram                        # for a run that is stopped before the sampler: engine/give_back.py
        return self.session, dict(model, **size, seconds=seconds + STILL / fps if seconds else (4 * ALONE - 3) / fps, fps=fps, levels=levels, bits=bits, device=device, say=say)

    def _end(self, session):
        """After session.run(): the text of the 'report' output. Also keeps the timings, unless that is switched off."""
        import folder_paths
        import torch
        from .engine import report
        actual.collect(session.reports)
        text_seconds, report.parts["text_seconds"], report.parts["file"] = report.parts["text_seconds"], None, None
        if self.keep_timings:
            file = Path(folder_paths.get_user_directory()) / "magi2_home" / "runs.jsonl"
            try:
                card = torch.cuda.get_device_properties(torch.cuda.current_device())
                for i, r in enumerate(session.reports):
                    report.keep(r, str(file), card=card.name, card_total_gb=card.total_memory / 1e9, text_seconds=None if i else text_seconds)
                report.parts["file"] = str(file)
                log.info("Timings of this clip added to %s. To switch this off: keep_timings in 'MAGI-2 Home Load Model'.", file)
            except OSError as e:
                log.warning("The timings of this clip could not be written to %s: %s", file, e)
        from .engine.settings import told
        return report.add("\n\n\n".join(report.text(r) for r in session.reports), told())

    def rest(self):
        """After every run, also one that failed or was stopped."""
        if not self.keep_ram and self.session is not None:
            from .engine.give_back import give_back
            self.keep_ram = True
            give_back(self.session)

    def check_lazy_status(self, text=None, seed=0, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        """ComfyUI calls this before it encodes the text. The first step does not depend on the prompt, so its reading starts now;
        and a wrong setting shows at once."""
        from comfy import model_management as mm
        look_ahead(graph, node_id)
        if text is not None:
            return []
        settings = _whole_size(settings)
        if vae is None and _is_picture(first_frame):
            raise ValueError(NEEDS_VAE)
        if first_frame is not None and (first_frame.shape[-1] not in (3, 4) or tuple(first_frame.shape[:2]) == (48, 1)):
            frame_size("first_frame", first_frame, settings["width"], settings["height"])
        ours = own_encoder(graph, node_id)
        if ours:
            from .engine.text import words_ahead
            words_ahead()
        session, settings = self._begin(node_id=node_id, **settings)
        from .engine.settings import TEXT_FILE, TEXT_OWN
        session.prepare(**settings, check=mm.throw_exception_if_processing_interrupted, text_gb=TEXT_OWN if ours else TEXT_FILE)
        return ["text"]

    def sample(self, *args, **settings):
        try:
            return self._sample(*args, **settings)
        finally:
            self.rest()

    def _sample(self, text, seed, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar

        from .engine.against import into
        settings["model"] = into(settings["model"], text)
        text, settings = _embedding(text), _whole_size(settings)
        from .engine.inputs import latent_frame
        notes = []
        frames = {} if first_frame is None else {0: latent_frame("first_frame", first_frame, vae, settings["width"], settings["height"], "crop", _say(node_id), notes)}
        from .engine.settings import note
        from .engine.when import length_note, short_steps
        if settings.get("sigmas") is None:
            notes.append(length_note(settings["steps"], short_steps(settings["model"].get("loras"))))
        for line in filter(None, notes):
            note(line)
        choice, shifts = settings["model"].get("small"), (settings["video_shift"], settings["audio_shift"])
        still = STILL if settings["seconds"] else 4 * ALONE - 4
        session, settings = self._begin(node_id=node_id, **settings)
        small = None
        if choice:
            from .engine.layout import lengths
            from .engine.own_noise import of_clip
            from .engine.small import for_clips
            (t, a), size = lengths(settings["seconds"], settings["fps"]), (settings["height"] // 16, settings["width"] // 16)
            pictures, heard = of_clip((t, *size), a, seed, settings.get("refs"), frames)
            small = for_clips(choice, pictures[None], None, settings["levels"], [heard], frames, shifts, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted)
        check, bar = mm.throw_exception_if_processing_interrupted, ProgressBar(1, node_id=node_id)

        def progress(done, total, clean):
            bar.update_absolute(done, total)
            if clean is not None and done < total:
                player.show(clean if isinstance(clean, list) else [clean], settings["fps"])

        from .engine import early
        from .engine.preview import Player
        with actual.timed(node_id):
            with early.offer(len(settings["levels"][0]) - 1), Player(node_id) as player:
                video, sound = session.run(text, seed=seed, frames=frames, check=check, progress=progress, **({"small": small} if small else {}), **settings)
            mm.soft_empty_cache()
            stats = HERE / "engine" / "audio_latent_stats.safetensors"
            return {"samples": Wan22().process_out(video.float()[None])}, Samples.of(video, sound, settings["fps"], stats, still), self._end(session)


class MAGI2HomeDecode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_TOOLTIPS = ("The frames.", "The sound, as long as the frames. Your own sound from guide_audio comes back unchanged with the sound options off.", "Frames per second.")
    FUNCTION = "decode"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True, True, True)           # the nodes after this one run once for every clip
    DESCRIPTION = "Turns what the sampler made into pictures and sound. Connect all three outputs to 'Create Video'. Several clips become several videos."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits."}), "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."})},
                "optional": {"video": (["all", *map(str, range(1, 101))], {"default": "all", "advanced": True, "tooltip": "If the sampler made several videos: which one to decode. all: every one, each as its own video."}),
                             "drop_last_frames": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The model makes a few more frames than you asked for, which nearly stand still. On: they are removed, with their sound. Off: they stay."}),
                             "treble_db": ("FLOAT", {"default": 0.0, "min": 0.0, "max": MAX_TREBLE_DB, "step": 0.5, "tooltip": "More treble, in dB. Try 3 for a dull voice. 0: unchanged."}),
                             "even_loudness": ("BOOLEAN", {"default": False, "tooltip": "Gently lifts quiet sounds and lowers loud ones."}),
                             "decoding": (["auto", "fast", "same as before"], {"default": "auto", "advanced": True, "tooltip": "auto: faster on RTX 50, with nearly the same picture. fast: also on RTX 30 and 40. same as before: ComfyUI's own way."}),
                             "clean_cuts": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Where one shot changes to the next, some pictures can show both over each other, or a crossfade of up to a second comes that nobody asked for. On: where that is clear, clean pictures beside them take their place. A crossfade that your prompt asks for stays. Off keeps them all."}),
                             "tile_size": ("INT", {"display_name": "tile_size (0: auto)", "default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "The most pixels on each side that are decoded at once. Smaller needs less of the card and takes longer. 0: the whole picture if the card has room, otherwise tiles."})},
                "hidden": {"graph": "PROMPT", "me": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            _part("ear_vae.pyt", "makes the sound")
        except FileNotFoundError as e:
            return str(e)
        return True

    def decode(self, samples, vae, video=("all",), drop_last_frames=(True,), treble_db=(0.0,), even_loudness=(False,), decoding=("same as before",), clean_cuts=(False,), tile_size=(0,), graph=(None,), me=(None,)):
        self._cuts = _say(me[0]) if clean_cuts[0] else None
        from .engine import cuts, film
        self._fades = bool(clean_cuts[0]) and not cuts.wanted(graph[0], me[0])
        from .engine.settings import changed
        clip, clips = 0 if video[0] == "all" else int(video[0]), [c for s in samples for c in _samples(s)]
        if clip > len(clips):
            changed(f"video: {len(clips)} instead of {clip}, because there {'is only 1 video' if len(clips) == 1 else f'are only {len(clips)} videos'}.")
            clip = len(clips)
        treble, even, trim = treble_db[0], even_loudness[0], drop_last_frames[0]
        if not 0 <= treble <= MAX_TREBLE_DB:
            wish, treble = treble, min(max(treble, 0.), MAX_TREBLE_DB)
            changed(f"treble_db: {treble:g} instead of {wish:g}. It goes from 0 to {MAX_TREBLE_DB:g} dB.")
        output = []
        for one in clips if clip == 0 else [clips[clip - 1]]:
            from .engine.fast_vae import way
            from .engine.frames import tile_size as tiles
            with way(decoding[0]), tiles(tile_size[0]):
                images, audio, fps = self._decode(one, vae[0], trim, *([decoding[0]] if not tile_size[0] and film.straight(graph[0], me[0]) else []))
            if treble or even:
                from .engine.sound_finish import finish
                rate = audio["sample_rate"]
                start = self._sound_start(one, rate, trim)
                audio = {**audio, "waveform": finish(audio["waveform"], rate, treble, even, start)}
            output.append((images, audio, fps))
        return tuple(list(x) for x in zip(*output))

    def _sound_start(self, samples, rate, drop_last_frames):
        return 0

    _cuts = None                                                     # says how many cuts were cleaned. None: they stay as they are
    _fades = False                                                   # crossfades that the prompt doesn't ask for become cuts, too

    def _decode(self, samples, vae, drop_last_frames, later=None):
        from .engine.loader import fewer_threads
        with fewer_threads():
            return self._decode_one(samples, vae, drop_last_frames, later)

    def _decode_one(self, samples, vae, drop_last_frames, later=None):
        """later: the setting `decoding`, if 'Save Clip' takes the pictures out of the decoder itself. Then only the sound is decoded here."""
        import torch
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar
        from .engine.ear_vae import decode
        from .engine import cuts, frames, inputs, report
        from .engine.rescue import Rescue
        from .engine.settings import free_ram_gb
        from .engine.soft_limit import limit
        start = time.time()
        video, sound, fps, stats = samples
        picture = video.shape[1] == 1 or drop_last_frames and 4 * video.shape[1] - 3 - samples.lead - samples.still == 1        # a still: it has no sound
        if picture and not samples.lead:                             # the first latent frame is the picture. The others only kept the pattern of dots away
            video = video[:, :1]
        silent = picture or not len(sound)
        file, mm = None if silent else _part("ear_vae.pyt", "makes the sound"), _empty_card(direct=False)
        if getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        stop, least = mm.throw_exception_if_processing_interrupted, video.shape[1] * 4 * video.shape[2] * video.shape[3] * 256 * 3 * 2 / 1e9            # GB of the frames with 16 bits
        latent = lambda: Wan22().process_out(video.float()[None])
        count, h, w = 4 * video.shape[1] - 3, 16 * video.shape[2], 16 * video.shape[3]
        first, last = (samples.lead, max(samples.lead + 1, count - samples.still)) if drop_last_frames else (0, count)
        if later and (picture or drop_last_frames and samples.blended or not frames.fits_here(vae, latent())):
            later = None

        say, long = self._cuts, cuts.longest(fps) if self._fades else 0

        def cleaned(count):
            if count:
                say(cuts.said(count))

        def took(seconds, shape=(count, h, w)):
            if report.parts["file"]:
                try:
                    report.keep(dict(part="decode", width=shape[2], height=shape[1], frames=shape[0], decode_seconds=seconds), report.parts["file"], card=torch.cuda.get_device_name())
                except (OSError, RuntimeError, AssertionError) as e:
                    log.warning("The time of decoding could not be written to %s: %s", report.parts["file"], e)

        def pictures():
            bar = ProgressBar(1)
            images, how = frames.decode(vae, latent(), stop, lambda done, total: bar.update_absolute(done, total))
            if how:
                log.info("Decode: %s", how)
            return images

        def trimmed(images):
            if drop_last_frames:
                if samples.blended:                                 # a clip made with 2.2.0 and a last picture: of its four frames, the first is blended with the clip, the last is the picture itself
                    images[-4] = images[-1]
                images = images[samples.lead:max(samples.lead + 1, len(images) - samples.still)]    # after decoding: with one latent less, the frames before would change too
            if say:
                cleaned(cuts.clean(images, long))
            return images

        with Rescue(samples, risky=not later and least > .8 * free_ram_gb()):
            images = None if later else pictures()
            _empty_card(direct=not picture)
            try:
                with torch.inference_mode():
                    wave = torch.zeros(1, 2, round(44100 * (1 if picture else count) / fps)) if silent else decode(file, stats, sound, mm.get_torch_device(), interrupt=stop)
            finally:
                mm.soft_empty_cache()
        spent = time.time() - start
        if later:
            images = self._later(samples, vae, later, (last - first, h, w, 3), first, last, latent, lambda: trimmed(pictures()), stop, least, lambda seconds: took(spent + seconds), cleaned if say else None)
        else:
            took(spent, images.shape)
            images = trimmed(images)
        start = first / fps
        wave = limit(wave, 44100)
        wave, rate = inputs.own_sound(None if silent else samples.own, sound, wave, start + len(images) / fps)
        start = round(start * rate)
        return images, {"waveform": wave[..., start:start + round(len(images) * rate / fps)], "sample_rate": rate}, fps

    def _later(self, samples, vae, decoding, shape, first, last, latent, usual, stop, least, took, cleaned):
        """The pictures of this clip as a film.Later: for 'Save Clip' in pieces, for everybody else as always."""
        import torch
        from comfy.utils import ProgressBar
        from .engine import cuts, film, frames
        from .engine.fast_vae import way
        from .engine.loader import fewer_threads
        from .engine.rescue import Rescue
        from .engine.settings import free_ram_gb

        def whole():
            start = time.time()
            with way(decoding), torch.inference_mode(), fewer_threads(), Rescue(samples, risky=least > .8 * free_ram_gb()):
                _empty_card(direct=False)
                images = usual()
            took(time.time() - start)
            return images

        def pieces(deep):
            _empty_card(direct=False)
            bar, spent = ProgressBar(1), 0.
            with way(decoding):
                some = frames.pieces(vae, latent(), deep, first, last, stop, lambda done, total: bar.update_absolute(done, total))
            try:
                while True:
                    start = time.time()
                    try:
                        with way(decoding):
                            piece = next(some)
                    except StopIteration:
                        break
                    spent += time.time() - start
                    yield piece
                took(spent)
            finally:
                some.close()
        return film.Later(shape, whole, (lambda deep: cuts.stream(pieces(deep), cleaned, cuts.longest(samples[2]) if self._fades else 0)) if cleaned else pieces)


from .engine.rescue import MAGI2HomeLoadLatent  # noqa: E402

NODE_CLASS_MAPPINGS = {"MAGI2HomeLoadModel": MAGI2HomeLoadModel, "MAGI2HomeLoadLoRA": MAGI2HomeLoadLoRA, "MAGI2HomeTextEncode": MAGI2HomeTextEncode, "MAGI2HomeSampler": MAGI2HomeSampler, "MAGI2HomeDecode": MAGI2HomeDecode, "MAGI2HomeLoadLatent": MAGI2HomeLoadLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeLoadModel": "MAGI-2 Home Load Model", "MAGI2HomeLoadLoRA": "MAGI-2 Home Load LoRA", "MAGI2HomeTextEncode": "MAGI-2 Home Text Encode",
                              "MAGI2HomeSampler": "MAGI-2 Home Sampler (old)", "MAGI2HomeDecode": "MAGI-2 Home Decode", "MAGI2HomeLoadLatent": "MAGI-2 Home Load Latent"}

_server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)            # download.py and the tests import this file without ComfyUI's server
if _server:
    download.routes(_server, installed)
