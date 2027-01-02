"""Fetches the files of MAGI-2: which there are, which weights fit the disk, and the download. For the node 'Load Model' and for download.py.

A file comes in pieces over several connections into NAME.part. NAME.part.json notes how far every piece is, so a download goes on after a stop, a lost connection or a
restart. It gets its name when its size and its SHA-256 are right. Only the files in FILES and EXTRAS are ever fetched. Needs neither torch nor ComfyUI.

Not with huggingface_hub: it deletes an unfinished file (version 2.8), and 16 connections are nearly as fast as its hf_xet: 0.9 and 1.1 GB/s on the same line."""
import base64
import bisect
import contextlib
import hashlib
import http.client
import json
import logging
import os
import shutil
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import deque
from typing import NamedTuple

from . import drives, partial
from .system import awake, long as _long, replace as _replace

log = logging.getLogger("MAGI-2 Home")
HUB = "https://huggingface.co"
OURS, ALISSON = ("Mamad8/MAGI-2-experts-1-2-4-bit", "0a5f83eb31ea4a8ac06aff92d7aec9d7d384ea66"), ("Alissonerdx/MAGI-2-ComfyUI", "56b78a60c4d55a9777d7a5eaa51a47ff7e3136d6")


class File(NamedTuple):
    name: str                                                        # as it is saved
    kind: str                                                        # ComfyUI's folder for it
    size: int
    sha: str
    source: tuple                                                    # repository and revision
    path: str                                                        # its name there
    does: str
    sub: str = ""                                                    # a folder in ComfyUI's folder
    cut: tuple = ()                                                  # (0, 1 or 2, bytes of the whole file[, partial.EARLIER]) for a part of partial.py: only its bytes are fetched


def _file(name, kind, size, sha, source, does, path=None, sub=""):
    return File(name, kind, size, sha, source, path or name, does, sub)


_LORA = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
FILES = {
    "ours": _file("magi2_1-2-4bit.safetensors", "diffusion_models", 318010491136, "34721ce44ca49d72913468f2d4937c2d460accc0526b309e2730c57ba3067916", OURS, "MAGI-2"),
    "1bit": _file("magi2_experts_1bit.safetensors", "diffusion_models", 60699994880, "43effaf01db1f0aef2eb77f43f028c6c3aa84372e520532205eabb4e97728437", OURS, "MAGI-2, 1 bit"),
    "2bit": _file("magi2_experts_2bit.safetensors", "diffusion_models", 118682053376, "9f1249946309084a10b44cf0f0645dfcf9eab8d02cc53aa6d00cdbdc045133ac", OURS, "MAGI-2, 2 bits"),
    "4bit": _file("magi2_experts_2bit_to_4bit.safetensors", "diffusion_models", 119361551104, "44a51120fb5fc254bc89d3126723caec2aab25ae4ae9235da40972d73c67a434", OURS, "MAGI-2, from 2 to 4 bits"),
    "trunk": _file("magi2_trunk_int8.safetensors", "diffusion_models", 19266903136, "ea7dc0529732dbb270288d9761e9e0ea61b04ed12571df57897cc7dd13bbd663", OURS, "MAGI-2, the rest"),
    "w4a8": _file("magi2_w4a8_int.safetensors", "diffusion_models", 274977049816, "da912b3ceae85f69dbb1f2897d39e1770710ed9ee41a944ba807a184dfe97815", ALISSON, "MAGI-2"),
    "qtip": _file("magi2_qtip_2bit.safetensors", "diffusion_models", 137270249600, "b04a9b47def13389c554f50eee032012e999ada9c9e2eada3140543764373eb2", ALISSON, "MAGI-2"),
    "mix": _file("magi2_qtip_15_mix.safetensors", "diffusion_models", 113111058024, "fbfdf9f0b21447e9c88a08aa9744eb0f328697b619ae06d1ca29df98b67e9e74", ALISSON, "MAGI-2"),
    "text": _file("qwen3.5_27b_w4a8_int.safetensors", "text_encoders", 18253926187, "418b9f9d3cf36605cb4c2b25449d2e8dc68c3f8ea404d7acbf0622a75dd9c9cb", ALISSON, "reads the prompt"),
    "vae": _file("wan2.2_vae.safetensors", "vae", 1409400960, "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156", ("Comfy-Org/Wan-2.2", "5df3a4a3ed0628002308022198249dbbbd045d09"),
                 "makes the pictures", "split_files/vae/wan2.2_vae.safetensors"),
    "sound": _file("ear_vae.pyt", "magi2", 591453838, "0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5", ("earlab/EAR_VAE", "5950873f1bca6d105fb873af8b68f43b05380093"),
                   "makes the sound", "pretrained_weight/ear_vae_44k.pyt"),
    "lora": _file(_LORA, "loras", 184062856, "74458244d1ef03e08453a5a26ceae137680c7c410ec4fb2eded40d55d7672da6", (ALISSON[0], "362e27c6d2750dec5cdbe06752180253da6315e7"), "8 steps instead of 16", "loras/" + _LORA),
    "preview": _file("lighttaew2_2_v2.safetensors", "vae_approx", 45684280, "8a85b34fcf31c639c8f9d66dc09ce5d63ead7c57910f54bc4089549306aa8c32", ("lightx2v/Autoencoders", "043793f3b3a2ea8db7d0ed8b5a0e8134436d529b"), "a sharper preview"),
}
MIX = FILES["mix"]
FILES.update({                                                       # MIX in three parts, see partial.py
    "mix_50": _file("magi2_qtip_15_mix_v2_50.safetensors", "diffusion_models", 62225843424, "d4ca3c6977ee5dfc449388e0839031c90f1e0afc48fd76c9e3c1beab397e6d9f", ALISSON, "MAGI-2 with half of its experts", MIX.path)._replace(cut=(0, MIX.size)),
    "mix_75": _file("magi2_qtip_15_mix_v2_50_to_75.safetensors", "diffusion_models", 25442725888, "6985da700318473a2060c0e28fef4822e6cc66a7b9d4929a12cef0c0fed24703", ALISSON, "a quarter more of the experts", MIX.path)._replace(cut=(1, MIX.size)),
    "mix_100": _file("magi2_qtip_15_mix_v2_75_to_100.safetensors", "diffusion_models", 25442725888, "dce58b7d7e3761469dc5a6a77eb25034ddd318cbae45d505862baa1b9a9676ad", ALISSON, "the other experts", MIX.path)._replace(cut=(2, MIX.size)),
})
PARTS = "mix_50", "mix_75", "mix_100"
FILES.update({                                                       # the same, as they were cut before 2.9.7
    "old_50": _file("magi2_qtip_15_mix_50.safetensors", "diffusion_models", 62225843424, "fc792aea6c932b8c80d4f6c3c237b50c0758dc6e81f3a70276f0481578c98b9a", ALISSON, "MAGI-2 with half of its experts", MIX.path)._replace(cut=(0, MIX.size, partial.EARLIER)),
    "old_75": _file("magi2_qtip_15_mix_50_to_75.safetensors", "diffusion_models", 25442725888, "e7bc70907e413430b11da2cbda9b6428d8414088653b2ab414b01c81eac69742", ALISSON, "a quarter more of the experts", MIX.path)._replace(cut=(1, MIX.size, partial.EARLIER)),
    "old_100": _file("magi2_qtip_15_mix_75_to_100.safetensors", "diffusion_models", 25442725888, "119d623284e3b12259a358a6c49ef6ecd615e1a9975d7ec33b70aa49cb02a003", ALISSON, "the other experts", MIX.path)._replace(cut=(2, MIX.size, partial.EARLIER)),
})
EARLIER = "old_50", "old_75", "old_100"
PREVIEW = "preview"                                                  # comes along when anything else is missing, but nobody is asked for it alone
_REFINER = ALISSON[0], "4b2635dd015e0e0d448cc88b98e4cde8fdf4ee07"
REFINER = {                                                          # for 'MAGI-2 Home Refiner'. Never part of a download that nobody asked for
    "refiner_int8": _file("magi2_refiner_int8_convrot.safetensors", "diffusion_models", 7010257912, "e215a61656fee506b52c2ab89ced424d2d208f49ffb8c102f04ae177f3c0aa8d", _REFINER, "the refiner", "magi2_refiner/magi2_refiner_int8_convrot.safetensors", "magi2_refiner"),
    "refiner_bf16": _file("magi2_refiner_bf16.safetensors", "diffusion_models", 13484643144, "0669f701131a813840d0ee6e98880baf9a5e4927fbdef2d6e0c1382d5ddec8e7", _REFINER, "the refiner, unpacked", "magi2_refiner/magi2_refiner_bf16.safetensors", "magi2_refiner"),
    "refiner_lora": _file("adapters.pt", "loras", 1175556185, "9ae700190bd8655c24c66ffc08b13ad44cd4dda4303c74493d131570d0d63e5b", _REFINER, "the refiner in one step", "loras/refiner_w1t7_1step_r128/adapters.pt", "refiner_w1t7_1step_r128"),
}
UPSCALER = {                                                         # for 'MAGI-2 Home Small Steps'. The first one is ours of today, and the only one that we offer. The others are there for saved workflows that name them
    "upscaler_v4": _file("wan2.2_latent_upscaler_v4_mamad8.safetensors", "latent_upscale_models", 234108016, "38f8ebd69b1a04ecb8f01f397c91f938c2de216f608c4751c098b10db6797e44", ("Mamad8/Wan2.2-Latent-Upscaler", "6e1ef0a97a6b85c8abee326baacadbe0a5e3b102"),
                  "enlarges the clip after the small steps"),
    "upscaler_v3": _file("wan2.2_latent_upscaler_v3_mamad8.safetensors", "latent_upscale_models", 234108026, "ec44d9935dabf979efd3632f6a28770ad94553358e84e2c9bb329e268edfe0b2", ("Mamad8/Wan2.2-Latent-Upscaler", "96547c3c9e917884a8ad62a34bc302e32565c2fc"),
                  "enlarges the clip after the small steps"),
    "upscaler_v2": _file("wan2.2_latent_upscaler_v2_mamad8.safetensors", "latent_upscale_models", 223951440, "06033c2fe292e479420b5a68cc5301a01ea037de4aba7b16b9d9e1aa50fe6308", ("Mamad8/Wan2.2-Latent-Upscaler", "291881a20e7aa6ce40d356a34fe15400665c577e"),
                  "enlarges the clip after the small steps"),
    "upscaler_v1": _file("wan2.2_latent_upscaler_v1_mamad8.safetensors", "latent_upscale_models", 59622288, "810303a9159c5db57260d40a30e6bfea2adf41825d1fe9220c41cd17119f3882", ("Mamad8/Wan2.2-Latent-Upscaler", "ac3fbb555cff89b1295449986b9150e3cd97f369"),
                  "enlarges the clip after the small steps"),
    "upscaler_lbh": _file("wan2.2_latent_resizer_fp16.safetensors", "latent_upscale_models", 102338840, "396dfdae0f5f004d88430aad220725f18d68e62f5b63080e9fd4f03d20f7a0df", ("LBH-123-AI/Wan-latent-Resizer", "668d5d6c9fda3f5606c11a690e3a19912cda3d21"),
                      "enlarges the clip after the small steps"),
}
WRITER = {                                                           # for 'MAGI-2 Home Idea' on a card that is too small for Qwen3.5-27B
    "writer_9b": _file("qwen3.5_9b_w4a8_gptq.safetensors", "text_encoders", 7343591088, "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c", ("Comfy-Org/Qwen3.5", "a3f61d217d07c6936174625ce5d06e6079e9393e"), "writes the prompts",
                       "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"),
}
LORAS = {                                                            # for 'MAGI-2 Home Load LoRA', if a workflow names one of them and it is not there. Alissonerdx's LoRA for 8 steps is in FILES
    "ludicrous": _file("magi2_ludicrous_preview_lora_bf16.safetensors", "loras", 1226907976, "b51401505aa5dc5c89f389bfdc57cb54393c187045197b5d5f889e5c7ef4e9c3", ("RadixArk/MAGI-2-Ludicrous-Preview", "a33239646ec4cd89ea9ab3a4772576298323d793"),
                       "6 steps instead of 16"),
    "sound_lora": _file("magi2_sound_lora_v3_mamad8.safetensors", "loras", 490910568, "c1c59bae94a6388b1c2cee83de50bf68ad286ab56d67a79dc45fbee33c4a9e2a", ("Mamad8/MAGI-2-sound-lora", "cda6aa1d42cb3b7be1a7cf2d529503c9f5cc45b5"),
                   "cleaner noises, the same picture"),
}
NEWEST = next(iter(UPSCALER.values())).name                          # also what 'Choose Quality' takes. web/download.js and the examples are compared with it in tests/test_download.py
CRISP = UPSCALER["upscaler_v1"].name                                 # what `detail` of 'Small Steps' mixes into v2 and later ones, if somebody sets it by hand


# The files of single nodes, offered only there: name -> (files, what the page says about those to choose from)
EXTRAS = {"refiner": (REFINER, {"refiner_int8": "INT8", "refiner_bf16": "BF16, unpacked"}), "upscaler": (UPSCALER, {}), "writer": (WRITER, {}), "lora": (LORAS, {})}
finders = {}                                                         # name -> its node's function: (what is chosen there) -> dict(one=keys of which one is needed, others=keys, folders=as in installed(), cut={key: folder}, and offer=a title if everything runs without them)
before = {}                                                          # name -> what is done with the same values before its download starts
# In the page's order: files, what the page says, whether we propose them by ourselves, and one more sentence (translated: HEARD in locales/words.py)
WEIGHTS = {
    "w4a8": (("w4a8",), "4 bits, best picture, for a fast SSD (7 GB/s)", True, "By Alissonerdx. On a slower SSD, a clip can take three times as long."),
    "mix": (("mix",), "1.5 bits, for a slower SSD or a small disk", True, "By Alissonerdx. Some fine detail is lost."),
    "mix_75": (PARTS[:2], "QTIP Mix with 75% of the experts", False, "Experimental. The clip comes out differently than with all. You can add the other experts later."),
    "mix_50": (PARTS[:1], "QTIP Mix with 50% of the experts", False, "Experimental. Skin gets smoother, and eyes and hair lose detail. 75% is the smallest size that we recommend. You can add the other experts later."),
    "mix_100": (PARTS, "the other experts of QTIP Mix", False, ""),
    "mix_old": (EARLIER, "the other experts for your earlier download", False, "The choice of experts for 75% and 50% is new. With the others, your files can use it too."),
    "ours": (("ours",), "ours, 1 to 4 bits", False, "1 to 4 bits: quality in the sampler sets how many. More: cleaner details, slower."),
    "qtip": (("qtip",), "Alissonerdx, 2 bits", False, ""),
    "ours_2bit": (("1bit", "2bit", "trunk"), "ours, 1 and 2 bits", False, ""),
}
FAST = 6.5                                                           # GB/s of an SSD that is sold with 7. From there on, 4 bits are our choice: a film of 30 s takes a tenth longer with them, a clip of 5 s about twice as long
ADDED = "mix_100", "mix_old"                                         # only offered if their first file is there
ALWAYS = "text", "vae", "sound"
RESERVE = 1_500_000_000                                              # bytes that stay free
PIECE, CONNECTIONS, BLOCK, PATIENCE, NOTE = 64 << 20, 16, 256 << 10, 30, 5.       # bytes, how many at once, bytes per read, seconds without an answer, seconds between two notes


def link(file, host=None):
    """Where a file comes from. HF_ENDPOINT names a mirror, as for huggingface_hub."""
    return f"{(host or os.environ.get('HF_ENDPOINT') or HUB).rstrip('/')}/{file.source[0]}/resolve/{file.source[1]}/{file.path}"


def gb(size):
    size /= 1e9
    return f"{size:.0f} GB" if size >= 99.5 else f"{size:.1f} GB" if size >= .95 else f"{size * 1000:.0f} MB"


class Stopped(Exception):
    pass


class Failed(RuntimeError):
    """Its text is for the user."""


# ---- what is there, and what fits

def whole(path, size):
    """True for a file that isn't cut off: it has this size, or, as another version, the one that its own header names."""
    try:
        there = os.path.getsize(path)
        if os.path.exists(str(path) + ".aria2"):                     # aria2 gives a file its full size long before it is finished
            return False
        if there == size or not str(path).endswith(".safetensors"):
            return there >= size
        with open(path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            return n < 100 << 20 and there >= 8 + n + max(v["data_offsets"][1] for k, v in json.loads(f.read(n)).items() if k != "__metadata__")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return False


def _noted(path):
    """What NAME.part.json says: [bytes there, their CRC] of every piece."""
    try:
        with open(_long(path + ".part.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _begun(file, folder):
    """Bytes that an earlier download left."""
    path = os.path.join(folder, file.name)
    note = _noted(path)
    try:
        return sum(n for n, _ in note["pieces"]) if note.get("sha") == file.sha and os.path.isfile(_long(path + ".part")) else 0
    except (KeyError, TypeError, ValueError):
        return 0


def _disk(folder):
    """(a number for its disk, free bytes) of a folder that need not exist yet"""
    folder = os.path.abspath(folder)
    while not os.path.isdir(folder) and os.path.dirname(folder) != folder:
        folder = os.path.dirname(folder)
    try:
        return os.stat(folder).st_dev, shutil.disk_usage(folder).free
    except OSError:                                                  # Windows: a drive that is unplugged or locked
        return folder, 0


def _reachable(folders):
    """Without the folders on drives that are gone, unless there are no others."""
    return [f for f in folders if _disk(f)[1]] or folders


def _place(keys, folders, broken, where, beside=False):
    """[(file, folder, bytes that are still to come)] of the files that aren't there yet. where: the number of the folder for the weights. beside: the other files go to the same drive."""
    result, drive = [], _disk(folders["diffusion_models"][where])[0] if beside else None
    for key in keys:
        file, some = FILES[key], folders[FILES[key].kind]
        if any(os.path.join(f, file.name) not in broken and os.path.isfile(os.path.join(f, file.name)) and os.path.getsize(os.path.join(f, file.name)) == file.size and whole(os.path.join(f, file.name), file.size) for f in some):
            continue
        folder = max(some, key=lambda f: _begun(file, f))            # goes on where it began, otherwise the first
        if key not in (*ALWAYS, "lora", PREVIEW) and where is not None and not _begun(file, folder):
            folder = some[where]
        if one := next((parts for parts in (PARTS, EARLIER) if key in parts), ()):        # they belong into one folder
            folder = next((f for f in some for part in one if os.path.isfile(os.path.join(f, FILES[part].name)) or _begun(FILES[part], f)), folder)
        elif beside and not _begun(file, folder):
            folder = next((f for f in some if _disk(f)[0] == drive), folder)
        result.append((file, folder, file.size - _begun(file, folder)))
    return result


def _coming(but):
    """[(file, folder, bytes)] that the other downloads still write."""
    return [x for name, job in {"": _job, **_extra_jobs}.items() if name != but and job and job.thread.is_alive() for x in job.rest()]


def _lack(plan, name=""):
    """How many bytes are missing on the disk that is worst off, below 0 if all fits, and the bytes that are free there"""
    disks, mine = {}, {_disk(folder)[0] for _, folder, _ in plan}
    plan = [*plan, *(x for x in _coming(name) if _disk(x[1])[0] in mine)]
    for _, folder, size in plan:
        disk, free = _disk(folder)
        disks[disk] = disks.get(disk, (0, 0))[0] + size, free
    return max(((need + RESERVE - free, free) for need, free in disks.values()), default=(0, 0))


def _fit(keys, folders, broken, where):
    """The plan in the first folder with enough room, and its _lack(). If none has enough, the one that lacks the least."""
    plans = [_place(keys, folders, broken, n, beside) for n in ([where] if where is not None else range(len(folders["diffusion_models"]))) for beside in (False, True)]
    best = None
    for plan in plans:
        lack = _lack(plan)
        if best is None or lack[0] < best[1][0]:
            best = plan, lack
        if lack[0] <= 0:
            return plan, lack
    return best


def survey(there, weights=None, where=None, lora=False, preview=False):
    """What is missing and what we propose. there: from nodes.installed(), its "speed" gives the GB/s of a folder's disk, or None. weights: a key of WEIGHTS, None: we choose. where: number of the folder for them.
    preview: also if nothing else is missing. Returns (plan, answer for the page)."""
    have, folders, broken = there["have"], {kind: some if kind == "diffusion_models" else _reachable(some) for kind, some in there["folders"].items()}, there["broken"]
    if weights not in (None, *WEIGHTS):
        raise Failed("These weights are not on the list of this version. Reload the page (F5) and choose again.")
    if where is not None and not (type(where) is int and 0 <= where < len(folders["diffusion_models"])):
        raise Failed("This folder is not on the list of this version. Reload the page (F5) and choose again.")
    size = lambda key: sum(FILES[f].size for f in WEIGHTS[key][0])
    rest = lambda key: sum(f.size for f, *_ in fits[key][0] if any(f is FILES[part] for part in (*PARTS, *EARLIER)))      # those that are there are not fetched again
    others = [key for key in ALWAYS if key not in have] + (["lora"] if lora and "lora" not in have else [])
    if PREVIEW not in have and folders.get(FILES[PREVIEW].kind) and (preview or others or weights or "weights" not in have):
        others.append(PREVIEW)
    fits = {key: _fit([*files, *others], folders, broken, where) for key, (files, *_) in WEIGHTS.items()}
    chosen, why = weights, ""
    if not chosen and "weights" not in have:
        first = [key for key, (_, _, propose, _) in WEIGHTS.items() if propose]
        at = next((folder for f, folder, _ in fits["w4a8"][0] if f is FILES["w4a8"]), None)
        if fits["w4a8"][1][0] <= 0 and (at and there.get("speed", lambda folder: None)(at) or 0) < FAST:
            first.remove("w4a8")                                     # it stays on the list, beside our choice
        started = sorted((key for key in WEIGHTS if key != "mix_old" and any(_begun(FILES[f], folder) for f in WEIGHTS[key][0] for folder in folders["diffusion_models"])), key=size)        # 50% before 75%: the rest can still be added
        chosen = next((key for key in [*started, *first] if fits[key][1][0] <= 0), first[-1])
    plan, (lack, free) = fits[chosen] if chosen else _fit(others, folders, broken, where)
    if lack > 0:
        why = f"Not enough space: {gb(free)} free. Free {gb(lack)} more" + (", or choose smaller weights." if chosen and any(fits[key][1][0] <= 0 and size(key) < size(chosen) for key in WEIGHTS) else ".")
    elif chosen:
        why = WEIGHTS[chosen][3]
    begun = sum(f.size - n for f, _, n in plan)
    if begun and lack <= 0:
        why = f"{gb(begun)} are there already."
    left, places = [], list(dict.fromkeys(folder for some in folders.values() for folder in some))
    for folder in places:                                            # unfinished files that this choice doesn't need
        left += [dict(name=f.name + ".part", folder=folder, size=n) for f in FILES.values() for n in [_begun(f, folder)] if n and not any(f is g and folder == h for g, h, _ in plan)]
    return plan, dict(
        missing=bool(plan), weights=chosen, why=why, lack=max(0, lack), need=sum(n for *_, n in plan), total=sum(f.size for f, *_ in plan), have=sorted(have), lora=dict(size=FILES["lora"].size, name=FILES["lora"].name),
        files=[dict(name=f.name, does=f.does, size=f.size, begun=f.size - n, folder=folder) for f, folder, n in plan], left=left,
        choices=[dict(key=key, says=says, top=propose, size=rest(key) or size(key), fits=fits[key][1][0] <= 0) for key, (_, says, propose, _) in WEIGHTS.items() if key not in ADDED or rest(key) and not any(f is FILES[WEIGHTS[key][0][0]] for f, *_ in fits[key][0])],
        folders=folders["diffusion_models"], where=next((folders["diffusion_models"].index(folder) for f, folder, _ in plan if f.kind == "diffusion_models"), None))


def survey_extra(name, values=(), weights=None):
    """The same for the files of one node. values: what is chosen in the nodes of this kind."""
    if name not in EXTRAS or name not in finders:
        raise Failed("These files are not on the list of this version. Reload the page (F5) and choose again.")
    (files, says), there = EXTRAS[name], finders[name](values)
    if weights is not None and weights not in says:
        raise Failed("These weights are not on the list of this version. Reload the page (F5) and choose again.")

    def place(keys):
        plan = []
        for key in keys:
            file = files[key]
            some = [os.path.join(f, file.sub) if file.sub else f for f in _reachable(there["folders"][file.kind])]
            folder = there["cut"].get(key) or max(some, key=lambda f: _begun(file, f))
            if key not in there["cut"] and not _begun(file, folder):
                folder = next((f for f in some if _disk(f)[1] >= file.size + RESERVE), some[0])
            plan.append((file, folder, file.size - _begun(file, folder)))
        return plan
    one = there["one"]
    chosen = weights if weights in one else next((key for key in one if place([key])[0][2] < files[key].size), one[0] if one else None)       # one that is begun goes first
    plan = place([*([chosen] if chosen else []), *there["others"]])
    lack, free = _lack(plan, name)
    begun = sum(f.size - n for f, _, n in plan)
    return plan, dict(
        offer=there.get("offer"), missing=bool(plan), weights=chosen, why=f"Not enough space: {gb(free)} free. Free {gb(lack)} more." if lack > 0 else f"{gb(begun)} are there already." if begun else "", lack=max(0, lack),
        need=sum(n for *_, n in plan), total=sum(f.size for f, *_ in plan), files=[dict(name=f.name, does=f.does, size=f.size, begun=f.size - n, folder=folder) for f, folder, n in plan],
        choices=[dict(key=key, says=says[key], size=files[key].size, fits=_lack(place([key, *there["others"]]), name)[0] <= 0) for key in one if key in says])


# ---- one file

def _context():
    """For https: the certificates of the system, and those that Python packages bring."""
    context = ssl.create_default_context()
    with contextlib.suppress(Exception):
        import certifi
        context.load_verify_locations(certifi.where())
    return context


@contextlib.contextmanager
def _alone(path):
    """Two downloads of the same file at once would disturb each other, also from two programs."""
    f, ours = open(path + ".part.lock", "a+b"), False
    try:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import errno
                import fcntl
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as e:
                    if e.errno in (errno.EAGAIN, errno.EACCES):      # other errors: a network drive without locks
                        raise
        except OSError:
            raise Failed(f"Another program is downloading {os.path.basename(path)} already. Wait until it has finished.") from None
        ours = True
        yield
    finally:
        f.close()
        if ours:                                                     # the other program's lock stays: without it, a third one could begin
            with contextlib.suppress(OSError):
                os.remove(path + ".part.lock")


HEADERS = {"User-Agent": "ComfyUI-MAGI2-Mamad", "Accept-Encoding": "identity"}
NEAR, MOST = 512 << 10, 8 << 20                                      # for the parts of a file: up to so many unneeded bytes are fetched along, which is quicker than another request; bytes per request


class Part:
    """A file on its way."""
    def __init__(self, file, folder, stop, broken=()):
        self.file, self.path, self.stop, self.replace = file, _long(os.path.join(folder, file.name)), stop, os.path.join(folder, file.name) in broken
        self.url, self.near = link(file), None                       # near: where the answers come from in the end. Asked directly, it saves the detour
        self.pieces, self.lock = [[0, 0] for _ in range(-(-file.size // PIECE))], threading.Lock()
        self.lines, self.planning = threading.local(), threading.Lock()                # only for Cut
        self.checked, self.failed, self.plain, self.trouble, self.heard, self.context = None, None, False, "", time.monotonic(), _context()

    done = property(lambda self: sum(n for n, _ in self.pieces))

    def _length(self, i):
        return min(PIECE, self.file.size - i * PIECE)

    def get(self, tick=lambda: None):
        """Fetches what is still missing, checks it and gives it its name."""
        if os.path.lexists(self.path) and not os.path.exists(self.path):
            raise Failed(f"{self.path} is a link that leads nowhere. Connect its drive, or delete the link.")
        if not self.replace and os.path.exists(self.path) and whole(self.path, self.file.size):
            if os.path.getsize(self.path) == self.file.size:
                return
            raise Failed(f"{self.path} is another version of this file. Rename or delete it, then press Download again.")
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with _alone(self.path):
                self._resume()
                for _ in range(2):
                    self._fill(tick)
                    if self._right(tick):
                        return self._finish()
                self._note()
            raise Failed(f"{self.file.name} arrived damaged twice. Press Download again, if possible in another network or without a proxy.")
        except OSError as e:
            raise self._disk_error(e) from e

    def _disk_error(self, e):
        if getattr(e, "errno", None) == 27 or getattr(e, "winerror", None) == 223:
            return Failed(f"The drive with {os.path.dirname(self.path)} takes no file as large as {self.file.name} ({gb(self.file.size)}). It is probably FAT32: choose another drive, or format it as exFAT or NTFS.")
        full = getattr(e, "errno", None) == 28 or getattr(e, "winerror", None) in (39, 112)
        return Failed(f"The disk is full. Free {gb(max(0, self.file.size - self.done) + RESERVE)}, then go on." if full else f"{os.path.dirname(self.path)} cannot be written: {e}")

    def _resume(self):
        note = _noted(self.path)
        with open(self.path + ".part", "ab") as f:
            there = f.seek(0, 2)
            if there > self.file.size:
                f.truncate(self.file.size)
        if note.get("sha") == self.file.sha and note.get("piece") == PIECE and len(note.get("pieces", ())) == len(self.pieces):
            self.pieces = [[n, crc] if 0 <= n <= self._length(i) and i * PIECE + n <= there else [0, 0] for i, (n, crc) in enumerate(note["pieces"])]

    def _note(self):
        """First the data goes onto the disk, then the note that it is there: after a power cut, the note is never ahead."""
        with self.lock:
            pieces = [list(p) for p in self.pieces]
        with open(self.path + ".part", "r+b") as f:
            os.fsync(f.fileno())
        with open(self.path + ".part.json.new", "w", encoding="utf-8") as f:
            json.dump(dict(sha=self.file.sha, piece=PIECE, pieces=pieces), f)
        try:
            _replace(self.path + ".part.json.new", self.path + ".part.json")
        except PermissionError:                                      # the next note comes in seconds. This one only tells where to go on
            log.debug("The note about %s could not be written.", self.file.name)

    def _over(self):
        return self.stop.is_set() or self.failed is not None

    def _fill(self, tick):
        while self.done < self.file.size:
            plain = self.plain                                       # a server that only sends whole files: one connection
            todo = deque(i for i, (n, _) in enumerate(self.pieces) if n < self._length(i))
            threads = [threading.Thread(target=self._work, args=(todo, plain), daemon=True) for _ in range(1 if plain else min(CONNECTIONS, len(todo)))]
            for t in threads:
                t.start()
            noted = time.monotonic()
            try:
                while any(t.is_alive() for t in threads) and not self._over():
                    threads[0].join(.2) if threads[0].is_alive() else time.sleep(.1)
                    tick()
                    if time.monotonic() - noted > NOTE:
                        self._note()
                        noted = time.monotonic()
            except OSError as e:                                     # a full disk: the connections must not go on writing
                self.failed = self._disk_error(e)
            late = time.monotonic() + 1
            for t in threads:                                        # one that still waits for an answer writes nothing any more
                t.join(max(0, late - time.monotonic()) if self._over() else None)
            if self.failed:
                with contextlib.suppress(OSError):
                    self._note()
            else:
                self._note()
            if self.stop.is_set():
                raise Stopped
            if self.failed:
                raise self.failed

    def _work(self, todo, plain):
        try:
            with open(self.path + ".part", "r+b", buffering=0) as f:
                while not self._over() and plain == self.plain:
                    try:
                        i = todo.popleft()
                    except IndexError:
                        return
                    self._fetch(f, i, plain)
        except Failed as e:
            self.failed = e
        except Exception as e:
            log.exception("The download failed")
            self.failed = Failed(f"The download failed: {e!r}")

    def _read(self, start, end, near, plain):
        """[(place, bytes)] from start to end of this file, as they arrive."""
        request = urllib.request.Request(near or self.url, headers={**HEADERS, **({} if plain else {"Range": f"bytes={start}-{end - 1}"})})
        with urllib.request.urlopen(request, timeout=PATIENCE, context=self.context if request.type == "https" else None) as answer:
            if not plain and answer.status != 206:
                self.plain = True
                return
            size = answer.headers.get("Content-Length") if plain else answer.headers.get("Content-Range", "").rpartition("/")[2]
            if size and size.isdigit() and int(size) != self.file.size:
                raise Failed(f"{request.host} has another {self.file.name}: {int(size):,} bytes instead of {self.file.size:,}. Update these nodes, then press Download again.")
            self.near = answer.geturl()
            while start < end and not self._over():
                data = answer.read(min(BLOCK, end - start))
                if not data:
                    raise ConnectionError("the connection broke off")
                yield start, data
                start += len(data)

    def _fetch(self, f, i, plain):
        tries = 0
        while self.pieces[i][0] < self._length(i) and not self._over() and plain == self.plain:
            before, near = self.done if plain else self.pieces[i][0], self.near
            start, end = (0, self.file.size) if plain else (i * PIECE + before, i * PIECE + self._length(i))
            try:
                for at, data in self._read(start, end, near, plain):
                    if self._over():
                        return
                    self._put(f, at, data)
                    self.heard, self.trouble = time.monotonic(), ""
                if self.plain != plain:
                    return
            except (OSError, http.client.HTTPException) as e:
                tries = 0 if (self.done if plain else self.pieces[i][0]) > before else tries + 1
                code = getattr(e, "code", None)
                if near:                                             # its address has run out: ask for a new one at once
                    self.near = None
                    if code and tries < 2:
                        continue
                elif code and 400 <= code < 500 and code not in (408, 425, 429) and tries >= 3:
                    raise Failed(f"{urllib.parse.urlsplit(self.url).netloc} does not give {self.file.name} (error {code}). Press Download again later. If it stays so, update these nodes.") from None
                self.trouble = str(getattr(e, "reason", "") or e) or type(e).__name__
                wait = e.headers.get("Retry-After", "") if code and e.headers else ""
                self.stop.wait(min(max(int(wait), 1), 300) if wait.isdigit() else min(30, .5 * 2 ** min(tries, 6)))
                if plain:                                            # it would begin at the first byte again: perhaps the server sends parts by now
                    self.plain = False

    def _put(self, f, at, data):
        """Writes what isn't there yet, and counts it."""
        data = memoryview(data)
        while data:
            i, inside = divmod(at, PIECE)
            part, (n, crc) = data[:PIECE - inside], self.pieces[i]
            new = part[max(0, n - inside):]
            if new:
                try:
                    f.seek(i * PIECE + n)
                    left = new
                    while left:
                        left = left[f.write(left):]
                except OSError as e:
                    raise self._disk_error(e) from e
                with self.lock:
                    self.pieces[i] = [n + len(new), zlib.crc32(new, crc)]
            data, at = data[len(part):], at + len(part)

    def _right(self, tick):
        """Compares the SHA-256. If it is wrong, the pieces that the disk changed come again, or all of them."""
        sha, self.checked = hashlib.sha256(), 0
        with open(self.path + ".part", "rb", buffering=0) as f:
            while data := f.read(8 << 20):
                if self.stop.is_set():
                    raise Stopped
                sha.update(data)
                self.checked += len(data)
                tick()
            if sha.hexdigest() == self.file.sha:
                return True
            wrong = []
            for i, (n, crc) in enumerate(self.pieces):
                f.seek(i * PIECE)
                now, left = 0, n
                while left and (data := f.read(min(left, 8 << 20))):
                    now, left = zlib.crc32(data, now), left - len(data)
                if now != crc or left:
                    wrong.append(i)
        log.warning("%s arrived damaged. Fetching %s again.", self.file.name, f"{len(wrong)} pieces" if wrong else "it")
        for i in wrong or range(len(self.pieces)):
            self.pieces[i] = [0, 0]
        self.checked, self.near = None, None
        return False

    def _finish(self):
        if not self.replace and os.path.exists(self.path) and whole(self.path, self.file.size):      # it came another way meanwhile
            os.remove(self.path + ".part")
        if os.path.exists(self.path + ".part"):
            _replace(self.path + ".part", self.path, tries=PATIENCE + 10, wait=1)       # Windows: after Stop and a quick new start, a thread of before holds the file until its server answers
        for end in (".part.json", ".aria2"):                         # .aria2: of the unfinished file that is replaced. With it, the new one would count as unfinished too
            with contextlib.suppress(OSError):
                os.remove(self.path + end)


class Cut(Part):
    """A part of a file, see partial.py: tens of thousands of small pieces of it. Each connection stays open for the next request, which makes that quick."""
    runs = None

    def _open(self, near):
        """This thread's connection, and what to ask it for."""
        place = urllib.parse.urlsplit(near)
        mine = self.lines.__dict__
        if mine.get("host") != (place.scheme, place.netloc):
            if mine.get("line"):
                mine["line"].close()
            proxy = urllib.request.getproxies().get(place.scheme) if not urllib.request.proxy_bypass(place.hostname) else None
            there = urllib.parse.urlsplit(proxy if "//" in proxy else "//" + proxy) if proxy else place
            kind = http.client.HTTPSConnection if place.scheme == "https" else http.client.HTTPConnection
            line = kind(there.hostname, there.port, timeout=PATIENCE, **({"context": self.context} if place.scheme == "https" else {}))
            if proxy and place.scheme == "https":
                line.set_tunnel(place.hostname, place.port or 443, _login(there))
            mine.update(host=(place.scheme, place.netloc), line=line, extra=_login(there) if proxy and place.scheme != "https" else {}, full=bool(proxy) and place.scheme != "https")
        return mine["line"], near if mine["full"] else urllib.parse.urlunsplit(("", "", place.path or "/", place.query, "")), mine["extra"]

    def _ask(self, start, end, near):
        """The bytes from start to end of the whole file."""
        if not near:                                                 # where they come from in the end
            with urllib.request.urlopen(urllib.request.Request(self.url, headers={**HEADERS, "Range": "bytes=0-0"}), timeout=PATIENCE, context=self.context if self.url.startswith("https") else None) as answer:
                if answer.status != 206:
                    raise Failed(f"{urllib.parse.urlsplit(self.url).netloc} only sends whole files here. Choose the whole QTIP Mix instead.")
                near = self.near = answer.geturl()
        line, what, extra = self._open(near)
        try:
            line.request("GET", what, headers={**HEADERS, **extra, "Range": f"bytes={start}-{end - 1}"})
            answer = line.getresponse()
            if answer.status != 206:
                raise urllib.error.HTTPError(near, answer.status, answer.reason, answer.headers, None)
            size = answer.headers.get("Content-Range", "").rpartition("/")[2]
            if size.isdigit() and int(size) != self.file.cut[1]:
                raise Failed(f"{urllib.parse.urlsplit(near).netloc} has another {self.file.path}: {int(size):,} bytes instead of {self.file.cut[1]:,}. Update these nodes, then press Download again.")
            while start < end:
                data = answer.read(min(BLOCK, end - start))
                if not data:
                    raise ConnectionError("the connection broke off")
                yield start, data
                start += len(data)
        finally:
            if start < end:                                          # what is left of the answer would come first at the next request
                line.close()

    def _plan(self):
        """What to fetch from where: the header of the whole file says it."""
        n, = struct.unpack("<Q", b"".join(d for _, d in self._ask(0, 8, self.near)))
        if not 2 < n < 100 << 20:
            raise Failed(f"{self.url} is no safetensors file.")
        head, runs = partial.cut(b"".join(d for _, d in self._ask(0, 8 + n, self.near)), self.file.cut[0], *self.file.cut[2:])
        if runs[-1][0] + runs[-1][2] != self.file.size:
            raise Failed(f"{self.file.name} would get another size than expected. Update these nodes, then press Download again.")
        self.runs = [(0, head, len(head)), *runs]
        self.begins = [to for to, *_ in self.runs]

    def _read(self, start, end, near, plain):
        with self.planning:
            if self.runs is None:
                self._plan()
        near, n = near or self.near, bisect.bisect_right(self.begins, start) - 1
        while start < end and not self._over():
            to, source, size = self.runs[n]
            if isinstance(source, bytes):
                data = source[start - to:end - to]
                yield start, data
                start, n = start + len(data), n + 1
                continue
            wanted, stop = [], None                                  # [(place in the whole file, place here, bytes)] of one request
            while n < len(self.runs) and self.runs[n][0] < end and not isinstance(self.runs[n][1], bytes):
                to, source, size = self.runs[n]
                a, b = max(start, to), min(end, to + size)
                if wanted and (source + a - to - stop > NEAR or source + a - to - wanted[0][0] >= MOST):
                    break
                b = min(b, a + MOST)
                wanted.append((source + a - to, a, b - a))
                stop = source + b - to
                if b < to + size:
                    break
                n += 1
            k = 0
            for at, data in self._ask(wanted[0][0], stop, near):
                while k < len(wanted) and wanted[k][0] < at + len(data):
                    place, here, size = wanted[k]
                    low, high = max(at, place), min(at + len(data), place + size)
                    if low < high:
                        yield here + low - place, data[low - at:high - at]
                    if place + size > at + len(data):
                        break
                    k += 1
            start = wanted[-1][1] + wanted[-1][2]


def _login(place):
    """The name and the password of a proxy's address, as a header."""
    if not place.username:
        return {}
    text = f"{urllib.parse.unquote(place.username)}:{urllib.parse.unquote(place.password or '')}"
    return {"Proxy-Authorization": "Basic " + base64.b64encode(text.encode()).decode()}


# ---- all files

class Job:
    """Fetches the files of a plan one after the other, in a thread of its own."""
    def __init__(self, plan, broken=()):
        self.plan, self.broken, self.stop, self.state, self.error = [(f, folder) for f, folder, _ in plan], broken, threading.Event(), "running", ""
        self.part, self.done, self.speeds, self.begun = None, {}, deque(), {f.name: f.size - n for f, _, n in plan}
        self.thread = threading.Thread(target=self._run, daemon=True, name="MAGI-2 download")

    def _run(self):
        awake(True)                                                  # until this thread ends
        try:
            for file, folder in self.plan:
                self.part = (Cut if file.cut else Part)(file, folder, self.stop, self.broken)
                log.info("Downloading %s (%s) into %s", file.name, gb(file.size), folder)
                self.part.get(self._tick)
                self.done[file.name] = file.size
            self.state = "done"
            log.info("All files of MAGI-2 are there.")
        except Stopped:
            self.state = "stopped"
        except Failed as e:
            self.state, self.error = "failed", str(e)
            log.error("%s", e)
        except Exception as e:
            self.state, self.error = "failed", f"The download failed: {e!r}"
            log.exception("The download failed")

    def _bytes(self):
        now = self.part and self.part.file.name
        return sum(self.done.get(f.name, self.part.done if f.name == now else self.begun[f.name]) for f, _ in self.plan)

    def rest(self):
        """[(file, folder, bytes)] that are still to come."""
        now = self.part and self.part.file.name
        return [(f, folder, f.size - self.done.get(f.name, self.part.done if f.name == now else self.begun[f.name])) for f, folder in self.plan]

    def _tick(self):
        now = time.monotonic()
        if not self.speeds or now - self.speeds[-1][0] >= .5:
            self.speeds.append((now, self._bytes()))
            while now - self.speeds[0][0] > 15:
                self.speeds.popleft()

    def status(self):
        done, total, part = self._bytes(), sum(f.size for f, _ in self.plan), self.part
        points = list(self.speeds)
        speed = max(0, (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])) if len(points) > 1 and points[-1][0] > points[0][0] else 0
        checking = part.checked if part and self.state == "running" else None
        waiting = part.trouble if part and checking is None and self.state == "running" and time.monotonic() - part.heard > 3 else ""
        return dict(state=self.state, done=done, total=total, speed=0 if waiting else round(speed), left=round((total - done) / speed) if speed and not waiting else None, file=part.file.name if part else "",
                    checking=None if checking is None else round(checking / part.file.size, 3), waiting=waiting, error=self.error, files=[f.name for f, _ in self.plan])


_job, _extra_jobs, _starting = None, {}, threading.Lock()                # _job: the files of 'Load Model'. _extra_jobs: those of EXTRAS, which can come at the same time


def _ending(job):
    """Stop and at once Download again: the old one ends first, or the press would only find a download that is about to stop."""
    if job is not None and job.stop.is_set():
        job.thread.join(PATIENCE)


def start(there, **choice):
    """Starts what survey() proposes, or leaves the download that is running alone."""
    global _job
    with _starting:
        _ending(_job)
        if _job is None or not _job.thread.is_alive():
            plan, answer = survey(there, **choice)
            if answer["lack"]:
                raise Failed(answer["why"])
            job = Job(plan, there["broken"])
            job.thread.start()
            _job = job
        return _job


def start_extra(name, values=(), weights=None):
    with _starting:
        job = _extra_jobs.get(name)
        _ending(job)
        if job is None or not job.thread.is_alive():
            before.get(name, lambda values: None)(values)
            plan, answer = survey_extra(name, values, weights)
            if answer["lack"]:
                raise Failed(answer["why"])
            job = Job(plan)
            job.thread.start()
            _extra_jobs[name] = job
        return job


def _drives(need):
    try:
        return drives.offers(need + RESERVE)[:3]
    except Exception as e:                                           # the files are more important than this offer
        log.warning("Other drives could not be looked at: %r", e)
        return []


def job_of(name):
    return _extra_jobs.get(name) if name else _job


def routes(server, look):
    """For the page. look: nodes.installed. A request names only keys of WEIGHTS and EXTRAS and the number of a folder, never a link or a path. ?for= names one of EXTRAS."""
    import asyncio
    from aiohttp import web
    from .updates import here

    def answer(body, begin=False, name="", at_home=False):
        if not isinstance(body, dict):
            raise Failed("The request holds no JSON object.")
        if name:
            values, weights = body.get("values", []), body.get("weights")
            if not (isinstance(values, list) and all(isinstance(v, str) for v in values) and isinstance(weights, (str, type(None)))):
                raise Failed("These files are not on the list of this version. Reload the page (F5) and choose again.")
            if begin:
                start_extra(name, values, weights)
            return {**survey_extra(name, values, weights)[1], "job": status(name)}
        choice, there = dict(weights=body.get("weights"), where=body.get("where"), lora=body.get("lora") is True), look()
        if not isinstance(choice["weights"], (str, type(None))):
            raise Failed("These weights are not on the list of this version. Reload the page (F5) and choose again.")
        if begin:
            start(there, **choice)
        said = survey(there, **choice)[1]
        if said["lack"] and at_home:
            said["drives"] = _drives(said["need"])
        return {**said, "job": _job and _job.status()}

    def use(body):
        """The answer names the drives, and the request one of them."""
        path = body.get("path") if isinstance(body, dict) else None
        try:
            drives.use(path)
        except OSError as e:
            raise Failed(f"This drive can't be used: {e.strerror or e}.") from e
        return {}

    def status(name):
        job = job_of(name)
        return job and job.status()

    async def reply(request, begin):
        try:
            body = await request.json()
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, answer, body, begin, request.query.get("for", ""), here(request)))
        except (Failed, ValueError) as e:
            return web.json_response({"error": str(e)}, status=400)
        except Exception as e:
            log.exception("The files could not be checked")
            return web.json_response({"error": str(e) or repr(e)}, status=500)

    @server.routes.post("/magi2_home/files")
    async def files(request):
        return await reply(request, False)

    @server.routes.post("/magi2_home/download")
    async def download(request):
        return await reply(request, True)

    @server.routes.post("/magi2_home/drive")
    async def drive(request):
        try:
            if not here(request):                                    # it makes a folder, and ComfyUI reads it from now on
                raise Failed("Only the page on the PC that runs ComfyUI can add a folder.")
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, use, await request.json()))
        except (Failed, ValueError) as e:
            return web.json_response({"error": str(e)}, status=400)

    @server.routes.get("/magi2_home/download")
    async def progress(request):
        return web.json_response({"job": status(request.query.get("for", ""))})

    @server.routes.post("/magi2_home/download/stop")
    async def stop(request):
        job = job_of(request.query.get("for", ""))
        if job:
            job.stop.set()
        return web.json_response({"job": job and job.status()})
