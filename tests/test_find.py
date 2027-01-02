"""'Load Model' and 'Load LoRA' find the files: what auto takes, chosen names, subfolders, slow and dead folders. The weights are made up and take no space. python tests/test_find.py"""
import importlib, json, logging, os, shutil, struct, sys, tempfile, threading, time, types
from pathlib import Path
from unittest.mock import patch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pack = types.ModuleType("magi2_pack"); pack.__path__ = [ROOT]; sys.modules["magi2_pack"] = pack
home, dead, lists = Path(tempfile.mkdtemp()), {}, {"n": 0}            # dead: folder -> an Event to wait for, or an error


def reach(folder):
    for f, what in list(dead.items()):
        if str(folder).startswith(f):
            if isinstance(what, Exception): raise what
            what.wait()


def folders(kind):
    if kind == "magi2": raise KeyError(kind)
    return [str(home / "models" / kind), *([str(home / "net")] if kind == "diffusion_models" else [])]


def names(kind):
    """As ComfyUI: all levels, with links to folders."""
    lists["n"] += 1
    for root in folders(kind): reach(root)
    return sorted({os.path.relpath(os.path.join(at, f), root) for root in folders(kind) for at, _, files in os.walk(root, followlinks=True) for f in files if f.endswith((".safetensors", ".bin"))})


def full(kind, name):
    return next((p for root in folders(kind) for p in [os.path.join(root, name)] if os.path.isfile(p)), None)


sys.modules["folder_paths"] = types.SimpleNamespace(models_dir=str(home / "models"), get_folder_paths=folders, get_filename_list=names, get_full_path=full)
P = importlib.import_module("magi2_pack.nodes")
O, C = importlib.import_module("magi2_pack.engine.one_size"), importlib.import_module("magi2_pack.engine.pieces")
P.FRESH, check_full = 0, C.check_full                                 # every question is asked again
said = []
P.log.setLevel(logging.INFO); P.log.addHandler(type("Keep", (logging.Handler,), {"emit": lambda self, r: said.append(r.getMessage())})())
OURS, QTIP, FOUR = P.MODEL, "magi2_qtip_2bit.safetensors", "magi2_w4a8_int.safetensors"


# ---- made-up weights: a real header, then nothing
def write(path, tensors, share=1., metadata=None, payloads=None):
    """tensors: name -> (type, shape). share: how much of the file is there."""
    head, at = {"__metadata__": metadata} if metadata else {}, 0
    for name, (kind, shape) in tensors.items():
        size = {"F32": 4, "I16": 2}.get(kind, 1)
        for n in shape: size *= n
        head[name] = {"dtype": kind, "shape": list(shape), "data_offsets": [at, at + size]}
        at += -(-size // 4096) * 4096
    text = json.dumps(head).encode(); text += b" " * (-(8 + len(text)) % 4096)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(8 + len(text) + int(at * share))
        for key, data in (payloads or {}).items():
            f.seek(8 + len(text) + head[key]["data_offsets"][0])
            f.write(data)


def theirs(a, b, layers=range(2, 38)):
    _, group, table, shape = O.FORMS[a, b]
    return {O._name(layer, w, k): v for layer in layers for w, rows, width in O.MATRICES for k, v in
            {"weight": ("U8", [4096, rows, width * a // b]), "weight_s_rel": ("F8_E4M3", [4096, rows, width // group]), "weight_s_channel": ("F32", [4096, rows]), table: ("F32", shape)}.items()}


def ours(tags=C.TAGS):
    result = {}
    for p, (tag, size) in enumerate(zip(C.TAGS, C.PIECES)):
        if tag in tags:
            for layer in range(2, 38):
                result[C._name(layer, f"experts.codes_{tag}")] = "U8", [4096, size]
                for w, rows in zip(("W_gate_up", "W_down"), C.ROWS):
                    result[C._name(layer, f"{w}.scale_{tag}")] = "F32", [4096, rows]
                    if p == 2: result[C._name(layer, f"{w}.mix_4bit")] = "U8", [4096, rows]
            result[f"table_{tag}"] = ("I16", [2, 4096]) if p == 2 else ("I8", [4096])
            result[f"error_{tag}"] = "F32", [36, 16, 3]
    return result


def in_parts(folder, n=41):
    all_, index = list(theirs(1, 2).items()), {}
    for i in range(n):
        name, some = f"model-{i + 1:05}-of-{n:05}.safetensors", dict(all_[i::n])
        write(folder / name, some); index.update(dict.fromkeys(some, name))
    (folder / P.INDEX).write_text(json.dumps({"weight_map": index}))


def entropack(path, layer=2):
    prefix = f"block.layers.{layer}.mlp.moe_mlp.W_gate_up"
    key = f"{prefix}.ep_slab_000"
    meta = {prefix: {"kind": "moe_entropack", "orig_shape": [4096, 4096, 512], "chunk_experts": 64}}
    write(path, {key: ("U8", [64])}, metadata={"entropack_meta": json.dumps(meta)})
    return key


def convrot(folder, quant_format="convrot_w4a4"):
    trunk_part, experts_part = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    trunk_key = "block.layers.0.attention.k_norm.weight"
    stem = "block.layers.2.mlp.moe_mlp.W_gate_up"
    marker = json.dumps(dict(format=quant_format, convrot=True, convrot_groupsize=256, quant_group_size=64, num_experts=4096)).encode()
    tensors = {f"{stem}.weight": ("I8", [4096, 4096, 256]), f"{stem}.weight_scale": ("F32", [4096, 4096]),
               f"{stem}.comfy_quant": ("U8", [len(marker)])}
    write(folder / trunk_part, {trunk_key: ("F32", [128])})
    write(folder / experts_part, tensors, payloads={f"{stem}.comfy_quant": marker})
    weight_map = {trunk_key: trunk_part, **dict.fromkeys(tensors, experts_part)}
    (folder / P.INDEX).write_text(json.dumps({"weight_map": weight_map}))


MAKE = {OURS: ours(), QTIP: theirs(1, 4), FOUR: theirs(1, 2)}
disk, net, own = home / "models" / "diffusion_models", home / "net", home / "models" / "magi2"


def scene(*files, full_check=False, **shares):
    """An empty PC with these files: name, or folder/name. shares: how much of ours, qtip, four is there."""
    for f in (home / "models", net): shutil.rmtree(f, ignore_errors=True)
    for f in (disk, net): f.mkdir(parents=True)
    for d in (P._known, P._listings, P._models, P._faults, P._since, P._there, P._warned, said): d.clear()
    P._fitting[:] = None, None
    C.check_full = O.check_full = check_full if full_check else lambda *a: None                 # test_files.py tests it. Here, a file with nothing in it stands for a finished one
    for f in files:
        name = Path(f).name; write(disk / f, MAKE[name], shares.get({OURS: "ours", QTIP: "qtip", FOUR: "four"}[name], 1.))


def auto():
    """The path that auto takes, below the folder with all models."""
    experts, trunk = P._files("auto", "auto")
    assert experts == [trunk] * 3, (experts, trunk)
    return Path(trunk).relative_to(home).as_posix().removeprefix("models/diffusion_models/")


def told(name="auto"):
    try: P._files(name, "auto")
    except (FileNotFoundError, RuntimeError) as e: return str(e)
    raise AssertionError(f"{name} was found")


def F_error(f, *given):
    try: f(*given)
    except ValueError as e: return e


def load(name="auto", trunk="auto"): return P.MAGI2HomeLoadModel().load(name, trunk, 0, -1)[0]


try:
    # ---- auto
    tries, P._reads = P._reads, lambda files, now=False: 0.                                                               # the SSD's speed isn't known
    for f in (OURS, QTIP, FOUR):
        scene(f); assert auto() == f and load()["weights"] == f"Model file: {f} (chosen by auto)", f
    inputs = P.MAGI2HomeLoadModel.INPUT_TYPES()["required"]["experts"]
    assert inputs[0] == ["auto", FOUR] and inputs[1]["default"] == "auto"
    scene(); in_parts(disk / "four"); assert auto() == "four" and list(P._found("experts")) == ["four"]                  # the folder's name says nothing
    scene(QTIP); in_parts(disk / "some" / "magi2_w4a8_int"); assert auto() == QTIP and "some/magi2_w4a8_int" in P._found("experts")
    scene(FOUR, QTIP); assert auto() == QTIP                                                                             # the smaller one is read faster
    scene(FOUR, QTIP, OURS); assert auto() == OURS and list(P._found("experts"))[0] == OURS
    tried = []
    for speed, name, more in ((5.5, QTIP, f"; left out: {FOUR}, because the SSD reads only 5.5 GB/s"), (6.5, FOUR, ""), (0., QTIP, "")):                    # 4 bits, if the SSD is fast enough. 0: nobody knows
        P._reads = lambda files, now=False: tried.append((files, now)) or speed
        scene(FOUR, QTIP); got = load()["weights"]; assert got == f"Model file: {name} (chosen by auto{more})" and auto() == name, got
        assert tried[0] == ([str(disk / FOUR)], True) and tried[-1] == ([str(disk / FOUR)], False), tried; tried.clear()                                   # a clip may test its own weights, the page waits while one runs
        for typed, name in ((3, QTIP), (7, FOUR)):
            assert P.MAGI2HomeLoadModel().load("auto", "auto", 0, -1, ssd_gb_s=typed)[0]["weights"].startswith(f"Model file: {name} (")
        assert P.MAGI2HomeLoadModel.IS_CHANGED("auto", "auto", ssd_gb_s=3) != P.MAGI2HomeLoadModel.IS_CHANGED("auto", "auto", ssd_gb_s=7) and P._files("auto", "auto", P.ANY)[1].endswith(QTIP) and not tried
    P._reads = lambda files, now=False: 20.
    scene(FOUR, QTIP, four=.5, full_check=True); assert auto() == QTIP                                                   # unfinished
    half = "magi2_qtip_15_mix_50.safetensors"; scene(QTIP); write(disk / half, MAKE[QTIP], 1.); assert auto() == QTIP
    scene(QTIP); in_parts(disk / "four"); assert auto() == "four"; scene(QTIP, OURS, FOUR); assert auto() == OURS
    scene(FOUR, QTIP); P._reads = tries; gb_s = tries([str(disk / FOUR)], True); assert gb_s > 0 and tries([str(disk / FOUR)]) == gb_s and auto() == (FOUR if gb_s >= 6.5 else QTIP), gb_s; assert tries([str(disk / "nothing")], True) == 0      # tested once, then remembered
    P._reads = lambda files, now=False: 0.
    scene(QTIP, FOUR); P._since[disk / QTIP] = ((disk / QTIP).stat().st_size, True)
    assert auto() == FOUR; P._since.clear(); assert auto() == QTIP                                                       # a form that runs since 2.9.0 comes after the others: an old workflow keeps its model
    half = "magi2_qtip_15_mix_50.safetensors"
    scene(FOUR); write(disk / half, MAKE[QTIP], 1.); assert half in P._found("experts") and auto() == FOUR                 # a whole model comes before a part of its experts
    scene(); write(disk / half, MAKE[QTIP], 1.); assert auto() == half
    second = disk / half.replace("_50.", "_50_to_75."); second.touch()                                                   # a model in three files: Download fetches the broken one again, not the first
    with patch.object(P, "_fault", lambda name, path: P._faults[path][1]):
        for named, wanted in ((second, second), (disk / half, disk / half), ("layer 3", disk / half)):
            P._faults[disk / half] = None, f"{named} has empty parts: 3 of 64 samples hold only zeros."
            assert P.installed()["broken"] == {str(wanted)}, P.installed()["broken"]
    print("auto takes ours, otherwise the smallest of theirs, in one file or in 41 parts")

    # ---- EntroPack
    scene(QTIP)
    ep = "entropack_2.3b_unified.safetensors"
    assert all(P._kinds(f"entropack_{bits}b_unified.safetensors") == ["experts"] for bits in (1.7, 2, 2.3, 3, 3.4))
    entropack(disk / ep)
    entropack(disk / "partial" / "entropack_2.3b_unified-00001-of-00041.safetensors")
    unrelated = disk / "partial" / "weights.safetensors"
    write(unrelated, {"weight": ("U8", [64])})
    (unrelated.parent / P.INDEX).write_text(json.dumps({"metadata": {"format": "pt"}, "weight_map": {"weight": unrelated.name}}))
    assert set(P._found("experts")) == {QTIP, ep}
    with patch.object(C, "read_index", return_value={}) as read_index:
        assert auto() == ep
        read_index.assert_called_once_with([str(disk / ep)] * 3)
    assert load(ep)["trunk"] == str(disk / ep)

    scene()
    mixed = "other/deep/renamed"
    folder = disk / mixed
    index = {}
    for i in range(41):
        name = f"part_{i:02}.safetensors"
        index[entropack(folder / name, i)] = name
    (folder / P.INDEX).write_text(json.dumps({"metadata": {"format": "magi2_entropack_v1", "mixed_bpp": True}, "weight_map": index}))
    assert list(P._found("experts")) == [mixed] and auto() == mixed
    assert load(mixed)["trunk"] == str(folder)
    print("EntroPack unified and mixed folders use their own trunk")

    # ---- a model from somebody else's workflow
    scene(QTIP); there = disk / QTIP; before = P.MAGI2HomeLoadModel.IS_CHANGED("other.safetensors", "gone.safetensors")
    got = P.MAGI2HomeLoadModel().load("other.safetensors", "gone.safetensors", 0, -1)[0]; assert got["trunk"] == str(there) and got["weights"] == f"Model file: {QTIP}"
    assert before and P.MAGI2HomeLoadModel.IS_CHANGED(QTIP, QTIP) == ""                                                     # once the file is there, the next Run takes it
    assert P._instead(QTIP) is P._instead("auto") is None and P._instead("a\\b/" + QTIP) is None and P._path("experts", "a/b/" + QTIP)[0] == str(there)      # the same file in another folder is the same file
    scene(QTIP, qtip=.5); C.check_full = O.check_full = check_full; P._faults.clear(); assert P._instead("other.safetensors") is None      # an unfinished one takes nobody's place
    scene(); assert P._instead("other.safetensors") is None
    print("a model that is not installed: the one that auto takes")

    # ---- ConvRot in parts with the trunk inside
    scene()
    name = "converted/checkpoints/MAGI-2-INT4-ConvRot"
    folder = disk / name
    convrot(folder, "int4")                                       # another packed INT4 marker in the same kind of shard
    old = time.time() - 100
    os.utime(folder, (old, old))
    assert not P._found("experts") and P.CONVROT_DOWNLOAD in told(name)
    convrot(folder)
    os.utime(folder, (old, old))                                   # a download can finish in place
    write(own / P.TRUNK, {"x": ("I8", [8])})
    inputs = P.MAGI2HomeLoadModel.INPUT_TYPES()["required"]["experts"]
    assert inputs[0] == ["auto", name] and P._fixed_weights(folder)
    assert auto() == name and load(name)["trunk"] == str(folder)

    # ---- LatentFlow: planes in folders of their own, the trunk beside them
    F = importlib.import_module("magi2_pack.engine.latentflow")
    scene()
    folder = disk / "lf_progressive"
    for plane in ("ternary", "2bit"):
        tensors = {i: {O._name(i, *k.split(".", 1)): (kind, shape) for k, (kind, shape, _) in F._shapes(plane).items()} for i in range(2, 38)}
        for i, some in tensors.items():
            write(folder / F.FOLDERS[plane] / f"layer_{i:02d}.safetensors", some)
        (folder / F.FOLDERS[plane] / P.INDEX).write_text(json.dumps({"weight_map": {k: f"layer_{i:02d}.safetensors" for i, some in tensors.items() for k in some}}))
    with patch.object(F, "check_full"):
        assert "holds only the experts" in str(F_error(F.trunk_of, folder))
        rest = folder / "magi2_lf_non_moe_w6a8.safetensors"
        write(rest, {"block.layers.2.mlp.moe_mlp.router.weight": ("F32", [4096, 512])}, metadata={"format": "lf_non_moe_w6a8"})
        assert set(P._found("experts")) == {"lf_progressive", *(f"lf_progressive/{F.FOLDERS[p]}" for p in ("ternary", "2bit"))}, P._found("experts")
        assert list(P._found("trunk")) == ["lf_progressive/" + rest.name]
        assert auto().startswith("lf_progressive") and load("lf_progressive")["trunk"] == str(folder)
        assert C.read_index(P._sources("lf_progressive", folder))["bits"] == 2 and C.read_index(P._sources("x", rest))["bits"] == 2
        assert C.read_index([str(folder / F.FOLDERS["ternary"])] * 3)["bits"] == 1.6
        write(disk / QTIP, MAKE[QTIP]); assert auto() == QTIP                                                            # LatentFlow only if nothing else is there
    print("LatentFlow is found with its planes and its trunk")

    # ---- nothing there
    scene(); nothing = told()
    asked = lambda name, gb, where: f"{name} was not found. Press Download in 'Load Model'. Or download it ({gb} GB) from {where} and put it in {disk}, then refresh the page."
    assert nothing == asked("magi2_qtip_15_mix.safetensors", 113, P.THEIRS) and told(OURS) == asked(OURS, 318, P.DOWNLOAD), nothing
    assert P.MAGI2HomeLoadModel.INPUT_TYPES()["required"]["experts"][0] == ["auto"]

    # ---- unfinished downloads
    scene(OURS, QTIP, ours=.6); assert auto() == QTIP and "is incomplete" in " ".join(said)
    assert load()["weights"] == f"Model file: {QTIP} (chosen by auto; unfinished or not readable: {OURS})"
    scene(FOUR, QTIP, qtip=.3); assert auto() == FOUR
    scene(FOUR); (disk / QTIP).touch(); (disk / OURS).write_bytes(b"123"); assert auto() == FOUR                          # just begun
    scene(QTIP); (disk / (OURS + ".part")).touch(); assert auto() == QTIP
    scene(OURS, ours=.6); assert auto() == OURS                                                                          # alone: the check before the clip says what is missing
    scene(QTIP, FOUR); in_parts(disk / "parts"); (disk / "parts" / "model-00007-of-00041.safetensors").unlink(); os.remove(disk / FOUR); assert auto() == QTIP
    scene(OURS, full_check=True); assert P._fault(OURS, disk / OURS) and "empty parts" in " ".join(said)                # the whole size is reserved, but nothing is written
    mix = "magi2_qtip_15_mix.safetensors"
    scene(QTIP); write(disk / mix, {**theirs(3, 16, range(2, 32)), **theirs(1, 4, range(32, 38))})
    assert auto() == mix
    scene(QTIP); write(disk / "magi2_qtip_small.safetensors", {k: (t, [*s[:-1], s[-1] // 2] if k.endswith(".weight") else s) for k, (t, s) in theirs(1, 4).items()})
    assert auto() == QTIP and "cannot read" in " ".join(said)                                                            # smaller, but in a form that we cannot read
    scene(OURS, QTIP, ours=.6); assert auto() == QTIP; write(disk / OURS, MAKE[OURS]); assert auto() == OURS             # finished meanwhile
    print("an unfinished file is taken only if there is no other")

    # ---- ours in separate files
    def separate(folder, *tags):
        for t in tags: write(folder / f"magi2_experts_{t}.safetensors", ours([t]))
    scene(QTIP); separate(disk, "1bit", "2bit"); assert auto() == QTIP and "trunk" in " ".join(said)
    write(own / P.TRUNK, {"x": ("I8", [8])}); assert auto() == QTIP and load()["weights"] == f"Model file: {QTIP} (chosen by auto; left out: magi2_experts_1bit.safetensors, because magi2_experts_2bit_to_4bit.safetensors is not there)"      # two of the three files: a complete model goes first, and nobody loads the two again
    write(disk / FOUR, MAKE[FOUR], .4); os.remove(disk / QTIP); assert load()["weights"] == f"Model file: magi2_experts_1bit.safetensors (chosen by auto; unfinished or not readable: {FOUR})"; os.remove(disk / FOUR); write(disk / QTIP, MAKE[QTIP])
    os.remove(disk / QTIP); experts, trunk = P._files("auto", "auto")                                                    # nothing else is there: at most 2 bits
    assert [e and Path(e).name for e in experts] == ["magi2_experts_1bit.safetensors", "magi2_experts_2bit.safetensors", None] and trunk == own / P.TRUNK
    write(disk / QTIP, MAKE[QTIP]); write(net / "elsewhere" / "magi2_experts_2bit_to_4bit.safetensors", ours(["4bit"])); experts, trunk = P._files("auto", "auto")
    assert experts == [str(disk / "magi2_experts_1bit.safetensors"), str(disk / "magi2_experts_2bit.safetensors"), str(net / "elsewhere" / "magi2_experts_2bit_to_4bit.safetensors")] and trunk == own / P.TRUNK      # all three, in two folders
    os.remove(disk / "magi2_experts_2bit.safetensors"); assert auto() == QTIP and "magi2_experts_2bit.safetensors was not found" in told("magi2_experts_1bit.safetensors")
    separate(net / "elsewhere", "2bit"); assert P._files("auto", "auto")[0][1] == str(net / "elsewhere" / "magi2_experts_2bit.safetensors")
    scene(); (disk / "mine").mkdir(); (disk / "mine" / "planes.bin").touch(); (disk / "mine" / "index.json").touch(); assert P._path("experts", "mine") == disk / "mine"

    # ---- folders, chosen names, Windows
    scene(f"a/{QTIP}", f"a/b/{FOUR}", f"a/b/c/{OURS}"); assert list(P._found("experts")) == [f"a/b/c/{OURS}", f"a/b/{FOUR}", f"a/{QTIP}"] and auto() == f"a/b/c/{OURS}"
    for name in (f"a/{QTIP}", f"a\\{QTIP}", f"a\\b\\{FOUR}"):
        assert P._files(name, "auto")[1] == str(disk / name.replace("\\", "/")) and load(name)["weights"] == f"Model file: {name}"      # a chosen name always wins
    scene(QTIP); write(own / "deep" / FOUR, MAKE[FOUR]); in_parts(own / "x" / "parts"); assert set(P._found("experts")) == {QTIP, f"deep/{FOUR}", "x/parts"}
    wrong = told(OURS); assert wrong.startswith(f"{OURS} was not found. Choose auto, or an installed file: {QTIP}") and P.DOWNLOAD in wrong, wrong
    wrong = told("../secret.safetensors"); assert "was not found" in wrong
    windows, P._from_comfyui = P._from_comfyui, lambda: {"experts": {f"a\\{QTIP}": str(disk / "a" / QTIP)}, "trunk": {}}
    scene(f"a/{QTIP}"); assert list(P._found("experts")) == [f"a\\{QTIP}"] and auto() == f"a/{QTIP}"                      # listed once, as ComfyUI writes it
    P._from_comfyui = windows
    if os.name != "nt":
        scene(QTIP); (home / "far").mkdir(); write(home / "far" / FOUR, MAKE[FOUR]); os.symlink(home / "far", disk / "link"); os.symlink(home / "far" / FOUR, disk / "magi2_w4a8_linked.safetensors")
        assert {f"link/{FOUR}", "magi2_w4a8_linked.safetensors"} < set(P._found("experts"))
        scene(); write(own / QTIP, MAKE[QTIP]); os.symlink("round", own / "round"); os.symlink(home / "unplugged" / OURS, own / OURS); old = time.time() - 100; os.utime(own, (old, old))
        assert auto().endswith(QTIP) and list(P._found("experts")) == [QTIP] and not said, said                           # a link in a circle hides nothing, and one to a file that is not there is no file
        write(home / "unplugged" / OURS, MAKE[OURS]); assert list(P._found("experts")) == [OURS, QTIP]                    # its drive is back: the folder's own date has not changed
    print("files in subfolders, links, names from Windows, chosen names")

    # ---- after a refresh
    scene(QTIP); assert list(P._found("experts")) == [QTIP]
    old = time.time() - 100; os.utime(disk, (old, old)); P._found("experts"); held = P._listings[str(disk)][1]
    P._found("experts"); assert P._listings[str(disk)][1] is held                                                       # remembered
    before = P.MAGI2HomeLoadModel.IS_CHANGED("auto", "auto"); assert before == P.MAGI2HomeLoadModel.IS_CHANGED("auto", "auto") and len(before) == 16 and not {"/", "\\"} & set(before), before      # ComfyUI writes it into every clip: no path
    write(disk / OURS, MAKE[OURS])
    assert list(P._found("experts")) == [OURS, QTIP] and P.MAGI2HomeLoadModel.IS_CHANGED("auto", "auto") != before and P.MAGI2HomeLoadModel.IS_CHANGED() == ""
    os.remove(disk / OURS); assert auto() == QTIP
    P.FRESH = 60; P._found("trunk"); n = lists["n"]; [P._found(k) for k in ("experts", "trunk") * 5]; assert lists["n"] == n; P.FRESH = 0      # one search serves both lists

    # ---- a network folder that stops answering, and one that never did
    def timed(question):
        start = time.monotonic(); answer = question(); return time.monotonic() - start, answer
    real, P._listing = P._listing, lambda folder: (reach(folder), real(folder))[1]
    scene(QTIP); write(net / OURS, MAKE[OURS]); both = [OURS, QTIP]; assert list(P._found("experts")) == both
    gate = dead[str(net)] = threading.Event(); write(net / FOUR, MAKE[FOUR]); write(disk / "magi2_qtip_new.safetensors", MAKE[QTIP])
    took, found = timed(lambda: list(P._found("experts"))); assert 1.9 < took < 2.5 and sorted(found) == sorted([*both, "magi2_qtip_new.safetensors"]), (took, found)
    took, found = timed(lambda: list(P._found("trunk"))); assert took < .3, took                                         # nobody waits for it twice
    slow = [line for line in said if "has not answered" in line]; assert len(slow) == 2 and sum(line.startswith(str(net)) for line in slow) == 1, slow
    assert f"{net} has not answered yet" in told("missing.safetensors")
    dead.clear(); gate.set(); [t.join() for t, _ in list(P._asked.values())]
    P.FRESH = 60; assert FOUR in P._found("experts"); P.FRESH = 0                                                        # the late answer
    scene(QTIP); gate = dead[str(net)] = threading.Event(); took, found = timed(auto); assert took < 2.5 and found == QTIP; dead.clear(); gate.set(); [t.join() for t, _ in list(P._asked.values())]
    scene(QTIP); write(net / OURS, MAKE[OURS]); P._found("experts"); dead[str(net)] = OSError(64, "The network name is no longer available")
    took, found = timed(lambda: list(P._found("experts"))); assert took < 1 and found == both and sum(line.startswith(str(net)) for line in said) == 1
    P._found("experts"); assert sum(line.startswith(str(net)) for line in said) == 1; P._listing = real; dead.clear()
    scene(QTIP); shutil.rmtree(net); assert auto() == QTIP and not said                                                   # a folder that does not exist is no fault
    print("a dead folder costs 2 seconds once and keeps its last files")

    # ---- LoRAs
    scene(); loras = home / "models" / "loras"
    for f in (loras / "a.safetensors", loras / "sub" / "b.safetensors", own / "loras" / "c.safetensors", own / "loras" / "x" / "y" / "z" / "d.safetensors", own / "loras" / "no.txt"): f.parent.mkdir(parents=True, exist_ok=True); f.touch()
    want = {"a.safetensors": loras / "a.safetensors", "sub/b.safetensors": loras / "sub" / "b.safetensors", "magi2/c.safetensors": own / "loras" / "c.safetensors", "magi2/x/y/z/d.safetensors": own / "loras" / "x" / "y" / "z" / "d.safetensors"}
    got = P._loras(); assert [n.replace("\\", "/") for n in got] == list(want) and {n.replace("\\", "/"): got.get(n) for n in got} == {n: str(p) for n, p in want.items()} and got.get("none") is None
    dead[str(loras)] = OSError("gone"); assert list(P._loras()) == list(got); dead.clear()
    print("LoRAs from both places, all levels")
finally:
    for d in dead.values():
        if isinstance(d, threading.Event): d.set()
    shutil.rmtree(home, ignore_errors=True)
print("all right")
