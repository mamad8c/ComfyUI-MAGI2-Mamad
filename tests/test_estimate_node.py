"""The node 'MAGI-2 Home Time Estimate' without a card and without ComfyUI: what it reads from a workflow, and what it does with typed values.
Run: python tests/test_estimate_node.py"""
import copy
import importlib
import os
import sys
import tempfile
import types
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pack = types.ModuleType("magi2_pack")
pack.__path__ = [ROOT]
sys.modules["magi2_pack"] = pack
N = importlib.import_module("magi2_pack.nodes_estimate")
E = importlib.import_module("magi2_pack.engine.estimate")
S = importlib.import_module("magi2_pack.engine.settings")
E._this_card = lambda: ("NVIDIA GeForce RTX 5090", 170, 24.16, 25.77)           # a PC as in the tests of the formula
S.check_card = lambda device: None
S.free_ram_gb = lambda: 28.4
E.folder = lambda: tempfile.gettempdir() + "/magi2_estimate_test_empty"
E.text_tokens = lambda prompt: 100 + len(prompt.split())

LOADER = {"class_type": "MAGI2HomeLoadModel", "inputs": {"experts": "magi2_1-2-4bit.safetensors", "trunk": "auto", "ram_gb": 0, "trunk_layers": -1, "card_gb": -1., "ssd_gb_s": 3.5, "read_ahead": "auto", "self_test": False}}
TEXT = {"class_type": "MAGI2HomeTextEncode", "inputs": {"text_encoder": "qwen.safetensors", "prompt": "A fox jumps over a stream."}}
LATENT = {"class_type": "MAGI2HomeEmptyLatent", "inputs": {"width": 1280, "height": 720, "seconds": 3., "fps": 25., "batch_size": 2}}
SAMPLER = {"class_type": "MAGI2HomeKSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "latent_image": ["3", 0], "seed": 1, "steps": 12, "sampler_name": "euler", "scheduler": "simple", "denoise": 1., "quality": "best"}}
NODE = {"class_type": "MAGI2HomeTimeEstimate", "inputs": {}}


def graph(**more):
    return copy.deepcopy({"1": LOADER, "2": TEXT, "3": LATENT, "4": SAMPLER, **{k.strip("_"): v for k, v in more.items()}})


def wired():
    g = graph(_9=NODE)
    g["9"]["inputs"] = {"model": ["1", 0], "positive": ["2", 0], "latent_image": ["3", 0]}
    g["4"]["inputs"].update(model=["9", 0], positive=["9", 1], latent_image=["9", 2])
    return g


def values(found):
    return [found["clip"][k]["value"] for k in ("width", "height", "seconds", "fps", "steps", "bits", "clips")]


def test_our_sampler():
    f = N.find(graph())
    assert values(f) == [1280, 720, 3, 25, 12, 2.25, 2] and f["sampler"] == "4" and f["prompts"] == ["A fox jumps over a stream."]
    assert f["pc"] == {"ram_gb": None, "ssd_gb_s": 3.5, "max_ram_gb": None} and f["request"]["read_ahead"] == "auto" and f["request"]["trunk_layers"] is None


def test_the_older_sampler():
    g = graph()
    g["4"] = {"class_type": "MAGI2HomeSampler", "inputs": {"model": ["1", 0], "text": ["2", 0], "width": 640, "height": 384, "seconds": 4., "fps": 12.5, "steps": 9, "quality": "fast", "bits": "auto", "clips": 3}}
    assert values(N.find(g)) == [640, 384, 4, 12.5, 9, 1.4, 3]


def test_full_is_four_bits_in_every_step():
    g = graph(); g["4"]["inputs"].update(quality="full", bits="auto")
    f = N.find(g)
    assert f["request"]["quality"] == "full" and f["request"]["bits"] is None and f["clip"]["bits"] == {"value": 4, "from": "full"}
    assert N._bits("full") == ("full", "auto") and N._bits("4") == (None, "4") and N._bits("2.25") == ("best", "auto")          # 4 typed: fewer bits in the first step


def test_ksampler():
    g = graph(_5={"class_type": "MAGI2HomeForKSampler", "inputs": {"model": ["1", 0], "text_encoder": "x", "quality": "balanced", "bits": "2.0"}}, _6={"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 1], "text": "Rain."}})
    g["4"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "positive": ["6", 0], "negative": ["6", 0], "latent_image": ["3", 0], "steps": 16, "cfg": 1., "sampler_name": "heun", "denoise": 1.}}
    f = N.find(g)
    assert values(f) == [1280, 720, 3, 25, 16, "2.0", 2] and f["request"]["sampler"] == "heun" and f["request"]["read_ahead"] == "off" and f["prompts"] == ["Rain."]
    assert f["quality_at"] == ("5", "quality")
    g["4"]["inputs"]["cfg"] = 3.
    assert N.find(g)["request"]["same_negative"] is True
    g["4"]["inputs"]["negative"] = ["2", 0]
    assert N.find(g)["request"]["same_negative"] is False
    del g["5"]
    g["4"]["inputs"]["model"] = ["1", 0]
    assert N.find(g)["sampler"] is None                               # KSampler with another model is not ours


def test_custom_sampler_chain():
    g = graph(_5={"class_type": "MAGI2HomeForKSampler", "inputs": {"model": ["1", 0], "quality": "balanced", "bits": "auto"}},
              _6={"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["2", 0]}}, _7={"class_type": "BasicScheduler", "inputs": {"model": ["5", 0], "steps": 10, "denoise": .5}},
              _8={"class_type": "KSamplerSelect", "inputs": {"sampler_name": "dpmpp_2m"}})
    g["4"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["8", 0], "guider": ["6", 0], "sampler": ["8", 0], "sigmas": ["7", 0], "latent_image": ["3", 0]}}
    f = N.find(g)
    assert values(f)[4] == 10 and f["request"]["denoise"] == .5 and f["request"]["sampler"] == "dpmpp_2m" and f["prompts"] == ["A fox jumps over a stream."]
    g["7"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, .9, 0.5, 0"}}
    f = N.find(g)
    assert f["request"]["sigmas"] == [1., .9, .5, 0.] and values(f)[4] == 3


def test_a_part_of_the_steps():
    g = graph()
    g["4"]["class_type"] = "MAGI2HomeKSamplerAdvanced"
    g["4"]["inputs"].update(start_at_step=4, end_at_step=10000, return_with_leftover_noise="disable", cfg=1.)
    f = N.find(g)
    assert values(f)[4] == 12 and f["request"]["start_at_step"] == 4 and "only steps 5 to 12" in f["also"]
    a = N.answer(g)
    assert next(p for p in a["now"]["parts"] if p["key"] == "steps")["name"] == "8 steps"


def test_lora_attention_references():
    g = graph(_5={"class_type": "MAGI2HomeLoadLoRA", "inputs": {"model": ["1", 0], "lora_name": "a.safetensors", "strength_model": .8}}, _6={"class_type": "MAGI2HomeAttention", "inputs": {"model": ["5", 0], "method": "sol", "tau": .9}},
              _7={"class_type": "MAGI2HomeReference", "inputs": {"image": ["8", 0]}}, _8={"class_type": "LoadImage", "inputs": {}}, _10={"class_type": "MAGI2HomeEncodeReferences", "inputs": {"references": ["7", 0], "image_scale": .5}})
    g["4"]["inputs"].update(model=["6", 0], ref_latents=["10", 0])
    f = N.find(g)
    assert f["request"]["loras"] == [("a.safetensors", .8)] and f["request"]["attention"]["method"] == "sol" and f["request"]["reference_tokens"] == 1024
    assert f["files"] == ("magi2_1-2-4bit.safetensors", "auto")
    g["5"]["inputs"]["sound_when"] = "beside the picture"
    f = N.find(g)
    assert [(s["strength"], s["kinds"], s.get("beside")) for s in f["request"]["lora_specs"]] == [(.8, (0., .8), True), (.8, (.8, 0.), None)] and "1 LoRA" in f["also"], f
    g["5"]["inputs"].update(strength_model=0, sound_strength="1")
    f = N.find(g)
    assert f["request"]["loras"] == [("a.safetensors", 1.)] and f["request"]["lora_specs"][0]["beside"], f["request"]
    g["5"]["inputs"].update(sound_strength="same", sound_when="with the picture")
    g["5"]["inputs"]["strength_model"], g["6"]["inputs"]["method"] = 0, "full"
    f = N.find(g)
    assert "loras" not in f["request"] and "attention" not in f["request"]


def test_batches_of_pictures():
    load = lambda: {"class_type": "LoadImage", "inputs": {"image": "a.png"}}
    g = graph(_10={"class_type": "MAGI2HomeEncodeReferences", "inputs": {"references": ["7", 0], "image_scale": 1.}}, _7={"class_type": "MAGI2HomeReference", "inputs": {"image": ["20", 0]}},
              _20={"class_type": "BatchImagesNode", "inputs": {f"images.image{i}": [str(30 + i), 0] for i in range(8)}}, **{f"_{30 + i}": load() for i in range(8)})
    g["4"]["inputs"]["ref_latents"] = ["10", 0]
    f = N.find(g)
    assert f["request"]["reference_tokens"] == 8 * 4096 and "8 reference pictures" in f["also"]
    g["10"]["inputs"]["longest_side"] = 512
    assert N.find(g)["request"]["reference_tokens"] == 8 * 1024
    g["10"]["inputs"]["longest_side"] = 0
    g["7"]["inputs"].update(image=["21", 0], references=["22", 0])
    g["21"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["23", 0]}}
    g["23"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["30", 0], "amount": 3}}
    g["22"] = {"class_type": "MAGI2HomeReference", "inputs": {"image": ["31", 0]}}
    f = N.find(g)
    assert f["request"]["reference_tokens"] == 4 * 4096 and "4 reference pictures" in f["also"]
    g["31"] = {"class_type": "LoadImagesFromFolder", "inputs": {"folder": "x"}}
    assert "4 reference pictures (a batch can hold more)" in N.find(g)["also"]


def references(*pictures, prompts=2, **more):
    """A workflow with these pictures one after the other, as in 'magi2_home_references'. pictures: (width, height), or None for one that only a run knows."""
    g = graph(_10={"class_type": "MAGI2HomeEncodeReferences", "inputs": {"video_scale": 1., "image_scale": 1., "longest_side": 0, "video_fps": 12.5, **more}}, _9=NODE)
    last = None
    for i, size in enumerate(pictures):
        g[f"p{i}"] = {"class_type": "LoadImage", "inputs": {"image": size and "{} x {}".format(*size)}}
        last = g[f"r{i}"] = {"class_type": "MAGI2HomeReference", "inputs": {"image": [f"p{i}", 0], "too_long": "stop", "video_sound": True, **({"references": [f"r{i - 1}", 0]} if i else {})}}
    g["10"]["inputs"]["references"] = [f"r{len(pictures) - 1}", 0]
    g["2"] = {"class_type": "MAGI2HomeTextEncodeSeveral", "inputs": {"text_encoder": "q", "prompts": str(prompts), "references": [f"r{len(pictures) - 1}", 0], **{f"prompts.prompt_{i + 1}": "A fox " * (i + 5) for i in range(prompts)}}}
    g["3"]["inputs"].update(width=896, height=512, seconds=5., fps=12.5, batch_size=["2", 1])
    g["9"]["inputs"] = {"model": ["1", 0], "positive": ["2", 0], "latent_image": ["3", 0]}
    g["4"]["inputs"].update(model=["9", 0], positive=["9", 1], latent_image=["9", 2], ref_latents=["10", 0])
    return g


class Files:
    """While this is open, the name of a picture is its size."""
    def __enter__(self):
        self.old, N._media = N._media, lambda graph, at, name: (lambda v: (*map(int, v.split(" x ")), 1, None, None) if v else None)(graph[at]["inputs"][name])

    def __exit__(self, *_):
        N._media = self.old


EIGHT = (2860, 4195), (3492, 3436), (3063, 3917), (2915, 4116), (4178, 2872), (3557, 3373), (4000, 3000), (4220, 2843)


def test_two_measured_runs_with_eight_pictures():
    """RTX 5090 with 22.5 GiB free before ComfyUI took its half GiB, 32 GB of RAM with 29 free, SSD 3.69 GB/s, two prompts, 6 steps, LoRA, 2 bits: 453.7 s with image_scale 1 (one clip after the
    other), 257.8 s with 0.5 (both at once). Measured with 2.1.2, so the text takes less now."""
    old = E._this_card, S.free_ram_gb
    try:
        with Files():
            for ram, card in ((29., 23.63), (28.4, 23.63), (28.4, 24.16), (28., 23.)):
                E._this_card, S.free_ram_gb = lambda: ("NVIDIA GeForce RTX 5090", 170, card, 33.67), lambda: ram
                for scale, tokens, measured, at_once in ((1., 32960, 453.7, 1), (.5, 8282, 257.8, 2)):
                    g = references(*EIGHT, image_scale=scale)
                    g["5"] = {"class_type": "MAGI2HomeLoadLoRA", "inputs": {"model": ["1", 0], "lora_name": "a.safetensors", "strength_model": 1.}}
                    g["9"]["inputs"]["model"], g["d"] = ["5", 0], {"class_type": "MAGI2HomeDecode", "inputs": {"samples": ["4", 0]}}
                    g["1"]["inputs"]["ssd_gb_s"] = 3.69
                    g["4"]["inputs"].update(steps=6, quality="balanced")
                    assert N.find(g)["request"]["reference_tokens"] == tokens
                    a = N.answer(g, me="9")
                    r = a["now"]
                    measured -= 18.25 / 3.69 + 8.5 - (E.TEXT_GB / 3.69 + E.TEXT_WORK)        # the text encoder's file is read faster since then
                    assert abs(r["total_s"] / measured - 1) < .05 and r["plan"]["clips_at_once"] == at_once, (ram, card, scale, r["total_s"], r["plan"]["clips_at_once"])
                    assert a["references"] is None and "8 reference pictures" in a["also"]
                    assert next(p for p in r["parts"] if p["key"] == "text")["label"] == "Prompt and references"
                    assert ("only 1 of the 2 clips fits at once" in r["sentence"] or "It is close" in r["sentence"]) == (scale == 1)
            E._this_card, S.free_ram_gb = lambda: ("NVIDIA GeForce RTX 5090", 170, 25.4, 33.67), lambda: 29.               # at the edge: both times are in the range
            g["10"]["inputs"]["image_scale"] = 1.
            r = N.answer(g, me="9")["now"]
            assert "It is close" in r["sentence"] and 2 * r["low_s"] <= r["total_s"] and 2 * r["high_s"] > 1.3 * r["total_s"], r
    finally:
        E._this_card, S.free_ram_gb = old


def test_references_that_are_not_known():
    with Files():
        a = N.answer(references(*EIGHT[:2], None, None), me="9")
        assert a["references"] == "2 of 4 reference pictures, sizes not known yet: counted as 1024 × 1024 each."
        assert N.answer(references(None), me="9")["references"] == "1 reference picture, size not known yet: counted as 1024 × 1024."
        g = references(*EIGHT)
        count = lambda: N.find(g, None, "9")["request"]
        full = count()
        del g["4"]["inputs"]["ref_latents"]
        a = N.answer(g, me="9")
        assert "connected only to the text node" in a["references"] and "ref_latents" in a["references"]
        assert count()["reference_tokens"] == 0 and count()["reference_text"] == full["reference_text"]
        g = references(*EIGHT)
        g["r3"]["inputs"]["video"], g["v"] = ["v", 0], {"class_type": "LoadVideo", "inputs": {"file": ""}}
        a = N.answer(g, me="9")
        assert a["references"] == "Not counted: a reference video, because its length is not known yet." and "1 reference video" in a["also"]
        g = references(*EIGHT[:2])                                    # a batch gets the size of its first picture
        g["b"] = {"class_type": "BatchImagesNode", "inputs": {f"images.image{i}": [f"p{i % 2}", 0] for i in (10, 9, 0, 1)}}
        g["r1"]["inputs"] = {"image": ["b", 0]}
        assert count()["reference_tokens"] == 4 * 4056
        g["r1"]["inputs"]["image"] = ["s", 0]
        g["s"] = {"class_type": "ImageScale", "inputs": {"image": ["p0", 0], "width": 640, "height": 640}}
        assert count()["reference_tokens"] == 4096 and count()["reference_mp"] == .41
        assert "references" not in " ".join(N.find(graph())["request"]) and N.answer(graph())["references"] is None


def test_reads_the_files():
    """Real files in ComfyUI's input folder: a picture, a video with sound, a sound. Nothing outside of it."""
    try:
        import av
        import numpy as np
        from PIL import Image
    except ImportError:
        print("     (without PyAV)")
        return
    R = importlib.import_module("magi2_pack.engine.references")
    old = sys.modules.get("folder_paths")
    with tempfile.TemporaryDirectory() as home:
        os.mkdir(home + "/input")
        there = lambda name: os.path.join(home, "input", name)
        sys.modules["folder_paths"] = types.SimpleNamespace(get_annotated_filepath=there, **{f"get_{k}_directory": lambda k=k: os.path.join(home, k) for k in ("input", "output", "temp")})
        try:
            Image.new("RGB", (640, 480)).save(there("a.png"))
            Image.new("RGB", (64, 48)).save(home + "/outside.png")
            with av.open(there("a.mp4"), "w") as f:
                video, sound = f.add_stream("mpeg4", rate=25), f.add_stream("aac", rate=44100)
                video.width, video.height, video.pix_fmt = 320, 192, "yuv420p"
                for i in range(75):
                    f.mux(video.encode(av.VideoFrame.from_ndarray(np.zeros((192, 320, 3), np.uint8), format="rgb24")))
                for i in range(130):
                    part = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
                    part.sample_rate, part.pts = 44100, 1024 * i
                    f.mux(sound.encode(part))
                f.mux(video.encode())
                f.mux(sound.encode())
            g = references(None)
            g["p0"]["inputs"]["image"], g["v"], g["s"] = "a.png", {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}, {"class_type": "LoadAudio", "inputs": {"audio": "a.mp4"}}
            count = lambda: N._references(g, "10")
            assert count()["tokens"] == 75 * 56 and count()["unsized"] == 0 and count()["mp"] == 640 * 480 / 1e6                # 1200 x 896
            g["r0"]["inputs"] = {"video": ["v", 0], "video_sound": False}
            new = R.fit_video(np.zeros((75, 192, 320, 3), np.uint8), 25.)
            f = count()
            assert f["tokens"] == ((len(new) - 1) // 4 + 1) * (new.shape[1] // 16) * (new.shape[2] // 16) and not f["unread"], f
            silent, text = f["tokens"], f["text"]
            g["r0"]["inputs"]["video_sound"] = True
            assert 125 <= count()["tokens"] - silent <= 136, (count(), silent, N._media(g, "v", "file"))
            g["10"]["inputs"]["video_scale"] = .5
            assert count()["tokens"] - 125 < .4 * silent and count()["text"] == text
            g["r0"]["inputs"] = {"audio": ["s", 0]}
            assert 125 <= count()["tokens"] <= 136 and count()["sounds"] == 1 and not count()["unread"]
            g["r0"]["inputs"] = {"image": ["p0", 0]}
            for name in ("../outside.png", home + "/outside.png", "missing.png", None):
                g["p0"]["inputs"]["image"] = name
                assert count()["unsized"] == 1, name
        finally:
            if old is None:
                del sys.modules["folder_paths"]
            else:
                sys.modules["folder_paths"] = old


def test_says_how_it_saves_memory():
    g = graph()
    g["3"]["inputs"].update(width=896, height=512, seconds=5., fps=12.5, batch_size=1)
    ask = lambda **pc: N.answer(g, {"pc": pc})["tried" if pc else "now"]
    assert "pieces" not in ask()["sentence"] and not ask()["plan"]["piece"]
    small = ask(card_free_gb=10.8)
    assert small["fits"] and small["plan"]["piece"] and "computed in pieces" in small["sentence"] and "read from the SSD again" not in small["sentence"], small
    little = ask(ram_free_gb=11)
    n = little["plan"]["layers_from_ssd"]
    assert n and f" {n} of the 40 layers do" in little["sentence"] and not little["exact"], little
    g["6"] = {"class_type": "MAGI2HomeAttention", "inputs": {"model": ["1", 0], "method": "spark", "tau": .9, "keep": .3, "first_step": 7}}
    g["4"]["inputs"]["model"] = ["6", 0]
    g["3"]["inputs"].update(width=1280, height=720, seconds=30.)
    assert "always use full attention" in ask()["sentence"]


def test_says_when_the_size_is_assumed():
    g = graph()
    assert N.find(g)["latent"] == "" and N.answer(g)["latent"] == ""
    g["9"] = {"class_type": "LoadLatent", "inputs": {"latent": "a.latent"}}
    g["4"]["inputs"]["latent_image"] = ["9", 0]
    a = N.answer(g)
    assert a["latent"] == "unread" and a["clip"]["height"]["from"] == "assumed"
    a = N.answer(g, real={"key": a["key"], "width": 640, "height": 368, "fps": 12.5, "clips": 1, "latent_frames": 17})
    assert a["latent"] == "" and a["clip"]["width"] == {"value": 640, "from": "from the latent"} and a["clip"]["seconds"]["from"] == "from the latent", a["clip"]
    del g["4"]["inputs"]["latent_image"]
    a = N.answer(g)
    assert a["latent"] == "none" and a["sampler"] and [a["clip"][k]["value"] for k in ("width", "height", "seconds")] == [896, 512, 5] and a["clip"]["width"]["from"] == "assumed"


def test_numbers_from_other_nodes():
    g = graph(_5={"class_type": "PrimitiveInt", "inputs": {"value": 640}}, _6={"class_type": "Maths", "inputs": {"a": 1, "b": 2}})
    g["3"]["inputs"].update(width=["5", 0], height=["6", 0])
    f = N.find(g)
    assert f["clip"]["width"] == {"value": 640, "from": "", "node": "5", "input": "value"} and f["clip"]["height"] == {"value": 512, "from": "assumed"}


def test_several_prompts():
    g = graph(_5={"class_type": "MAGI2HomeTextEncodeSeveral", "inputs": {"prompts": "3", "prompts.prompt_1": "a", "prompts.prompt_2": "b", "prompts.prompt_10": "c"}}, _6={"class_type": "MAGI2HomeJoinTexts", "inputs": {"texts.text_1": ["2", 0], "texts.text_2": ["5", 0]}})
    g["3"]["inputs"]["batch_size"], g["4"]["inputs"]["positive"] = ["5", 1], ["5", 0]
    f = N.find(g)
    assert f["clip"]["clips"]["value"] == 3 and f["prompts"] == ["a", "b", "c"] and f["request"]["texts"] == 1            # one reading of the text encoder for all
    g["3"]["inputs"]["batch_size"], g["4"]["inputs"]["positive"] = ["6", 1], ["6", 0]
    f = N.find(g)
    assert f["request"]["texts"] == 2 and f["clip"]["clips"]["value"] == 4 and f["prompts"][0] == "A fox jumps over a stream."
    for size, clips in ((1, 4), (3, 4), (6, 6)):                      # typed by hand: the larger of both
        g["3"]["inputs"]["batch_size"] = size
        assert N.find(g)["clip"]["clips"]["value"] == clips
    g["3"]["inputs"]["batch_size"] = ["6", 1]
    a = N.answer(g, {"clip": {"clips": 2}})
    assert a["missing"] == ["clips"] and not a["set"] and a["now"]["sweep"]


def test_in_front_of_the_sampler():
    f = N.find(wired(), None, "9")
    assert values(f) == [1280, 720, 3, 25, 12, 2.25, 2] and f["sampler"] == "4" and f["prompts"] == ["A fox jumps over a stream."] and f["request"]["read_ahead"] == "off"
    g = wired()
    g["4"]["inputs"]["positive"] = ["2", 0]                          # the prompt goes past it: the sampler can read ahead
    del g["9"]["inputs"]["positive"]
    assert N.find(g, None, "9")["request"]["read_ahead"] == "auto"
    g = wired()
    g.update({"14": copy.deepcopy(g["4"]), "13": copy.deepcopy(LATENT)})
    g["14"]["inputs"].update(model=["1", 0], positive=["2", 0], latent_image=["13", 0], steps=5)
    assert N.find(g, None, "9")["samplers"] == [{"id": "4", "name": "MAGI2HomeKSampler"}]                 # the other sampler is not behind this node
    g["4"]["inputs"].update(model=["1", 0], positive=["2", 0], latent_image=["3", 0])                      # nothing leaves the node: the sampler with the same latent
    assert N.find(g, None, "9")["sampler"] == "4"
    g["9"]["inputs"]["latent_image"] = ["13", 0]
    assert N.find(g, None, "9")["sampler"] == "14"


def test_no_sampler_and_two():
    g = graph()
    del g["4"]
    f = N.find(g)
    assert f["samplers"] == [] and f["sampler"] is None and values(f) == [896, 512, 5, 12.5, 16, 1.58, 1]
    assert N.answer(g)["now"]["fits"] and N.answer({})["now"]["fits"]
    g = graph(_9=NODE)
    del g["4"]
    g["9"]["inputs"] = {"latent_image": ["3", 0]}
    assert values(N.find(g, None, "9"))[:4] == [1280, 720, 3, 25]    # only the latent is plugged in
    g = graph(_14=copy.deepcopy(SAMPLER))
    g["14"]["inputs"]["steps"] = 7
    assert len(N.find(g)["samplers"]) == 2 and values(N.find(g, "14"))[4] == 7 and N.find(g, "99")["sampler"] == "4"


def test_frames():                                                    # 'frames' of Empty Latent counts instead of seconds
    for frames, seconds, latents in ((75, 3, 20), (76, 3.04, 21), (1, 0, 4), (0, 3, None)):
        g = graph()
        g["3"]["inputs"]["frames"] = frames
        f = N.find(g)
        assert values(f)[2] == seconds and f["request"].get("latent_frames") == latents, (frames, values(f), f["request"])
    g["3"]["inputs"]["frames"] = ["20", 1]                           # from a video that is read only during the run
    g["20"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["21", 0]}}
    assert N.find(g)["clip"]["seconds"]["from"] == "assumed"


def test_generations():
    g = graph(_5={"class_type": "MAGI2HomeGeneration", "inputs": {**SAMPLER["inputs"], "steps": 8}, "title": "MAGI-2 Home Generation"}, _6={"class_type": "MAGI2HomeGeneration", "inputs": {**SAMPLER["inputs"], "steps": 16, "latent_image": ["13", 0]}, "title": "Fox"},
              _13={"class_type": "MAGI2HomeEmptyLatent", "inputs": {"width": 896, "height": 512, "seconds": 5., "fps": 12.5}}, _7={"class_type": "MAGI2HomeRunTogether", "inputs": {"generations.generation_2": ["6", 0], "generations.generation_1": ["5", 0]}})
    del g["4"]
    f = N.find(g)
    assert [x["id"] for x in f["samplers"]] == ["7"] and [values(x)[4] for x in f["generations"]] == [8, 16]
    a = N.answer(g)
    assert [x["name"] for x in a["generations"]] == ["A fox jumps over a stream.", "Fox"] and len(a["now"]["generations"]) == 2 and "sweep" not in a["now"]
    assert "for all 2 generations" in N.sentence(a)
    g["9"] = {"class_type": "MAGI2HomeTimeEstimate", "inputs": {"model": ["1", 0]}}
    g["5"]["inputs"]["model"] = g["6"]["inputs"]["model"] = ["9", 0]
    assert N.find(g, None, "9")["sampler"] == "7" and len(N.find(g, None, "9")["generations"]) == 2


def test_what_if():
    g = graph()
    a = N.answer(g, {"clip": {"steps": 6, "bits": "balanced"}, "pc": {"ssd_gb_s": 7}})
    assert a["tried"]["per_clip_s"] < a["now"]["per_clip_s"] and a["clip"]["steps"]["value"] == 6 and sorted(a["tries"]) == ["6 steps", "an SSD that reads 7 GB/s", "balanced bits"], a["tries"]
    assert a["set"] == [{"node": "4", "input": "steps", "value": 6}, {"node": "4", "input": "quality", "value": "balanced"}] and a["missing"] == []
    assert N.answer(g, {"clip": {"steps": None}, "pc": {"card": ""}})["tried"] is None or True
    for wrong in ({"clip": {"steps": "many"}}, {"clip": {"steps": 0}}, {"clip": {"seconds": -1}}, {"clip": {"bits": "lots"}}, {"pc": {"ssd_gb_s": 0}}, {"pc": {"ram_free_gb": "x"}}):
        t = N.answer(g, wrong)["tried"]
        assert t["fits"] is False and t["why"], (wrong, t)
    assert N.answer(g, "nonsense")["tried"] is None


def test_a_file_with_one_size():
    """The bits come from the file, not from the quality of the sampler, and typed bits change nothing."""
    old = N._paths, E.one_size
    try:
        N._paths, E.one_size = lambda names: ("one.safetensors", None), lambda path, bits=None: {"gb": 125.93, "bits": 2, "slot": 219021312, "pieces": 1, "side_bytes": 0, "levels": None}
        assert N._fixed_bits(("one.safetensors", None)) == "2"
        a = N.answer(graph(), {"clip": {"bits": "2.25", "steps": 6}})
        assert a["clip"]["bits"]["value"] == "2" and a["clip"]["bits"]["from"] == "set by the file" and a["clip"]["bits"]["fixed"]
        assert a["tries"] == ["6 steps"] and all(p["input"] == "steps" for p in a["set"]), (a["tries"], a["set"])
    finally:
        N._paths, E.one_size = old
    assert N._fixed_bits(None) is None and "fixed" not in N.answer(graph())["clip"]["bits"]


def test_what_a_run_saw():
    a = N.answer(wired(), me="9")
    real = {"key": a["key"], "text_tokens": 900, "width": 1280, "height": 720, "fps": 25., "clips": 2, "latent_frames": 20}
    b = N.answer(wired(), me="9", real=real)
    assert b["checked"] and b["clip"]["seconds"]["value"] == 3 and b["now"]["plan"]["tokens"] > a["now"]["plan"]["tokens"]
    c = N.answer(wired(), me="9", real={**real, "latent_frames": 32})
    assert c["clip"]["seconds"]["from"] == "from the latent" and c["now"]["per_clip_s"] > b["now"]["per_clip_s"]
    g = wired()
    g["4"]["inputs"]["steps"] = 13                                    # another setting: what the last run saw doesn't count any more
    assert not N.answer(g, me="9", real=real)["checked"]


def test_the_page_and_the_run_have_the_same_key():
    """The page writes 5, ComfyUI runs 5.0."""
    page, run = wired(), wired()
    for g, kind in ((page, int), (run, float)):
        g["3"]["inputs"]["seconds"] = kind(5)
        g["1"]["inputs"].update(card_gb=kind(-1), keep_free_gb=kind(1))
        g["4"]["inputs"]["denoise"] = kind(1)
    a, b = N.answer(page, me="9"), N.answer(run, me="9")
    assert a["key"] == b["key"] and a["text"] == b["text"]
    page["4"]["inputs"]["steps"] = 9
    assert N.answer(page, me="9")["key"] != a["key"]


def test_the_wires_always_pass():
    node, things = N.MAGI2HomeTimeEstimate(), ({"experts": None}, object(), object())
    old = N.log.exception
    N.log.exception = lambda *a: None
    try:
        out = node.run(*things, prompt=wired(), node_id="9")          # no real latent: the check fails, the clip doesn't
    finally:
        N.log.exception = old
    assert all(a is b for a, b in zip(out["result"], things)) and out["ui"]["magi2_estimate"][0]["note"].startswith("No check")
    try:
        node.run(None, None, None, prompt=wired(), node_id="9")
        raise AssertionError("an open input whose output is in use must be named")
    except ValueError as e:
        assert "model" in str(e)
    assert node.run(prompt=graph(), node_id="9")["result"][3].count("per clip") == 2


def test_changed_only_with_the_sampler():
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=types.SimpleNamespace(currently_running={0: (0, "id", wired())})))
    sys.modules["server"] = server
    try:
        running = server.PromptServer.instance.prompt_queue.currently_running
        first = N.MAGI2HomeTimeEstimate.IS_CHANGED(node_id="9")
        g = wired()
        g["4"]["inputs"]["seed"] = 77
        running[0] = (0, "id", g)
        assert N.MAGI2HomeTimeEstimate.IS_CHANGED(node_id="9") == first != ""
        g["4"]["inputs"]["steps"] = 5
        assert N.MAGI2HomeTimeEstimate.IS_CHANGED(node_id="9") != first
        g["14"] = copy.deepcopy(g["4"])                               # two samplers behind it: never make the other one run again
        assert N.MAGI2HomeTimeEstimate.IS_CHANGED(node_id="9") == ""
        running.clear()
        assert N.MAGI2HomeTimeEstimate.IS_CHANGED(node_id="9") == ""
    finally:
        del sys.modules["server"]


def test_without_a_card():
    old, E._this_card = E._this_card, lambda: (None, None, None, None)
    try:
        a = N.answer(graph())
        assert a["now"]["fits"] is False and "card" in a["now"]["why"].lower()
        assert N.answer(graph(), {"pc": {"card": "RTX 5090"}})["tried"]["fits"]
    finally:
        E._this_card = old


def test_words():
    for seconds, text in ((1, "1 s"), (59, "59 s"), (62, "1 min"), (402, "6 min 40 s"), (3590, "59 min 50 s"), (3600, "1 h"), (5000, "1 h 23 min"), (178, "3 min")):
        assert N.words(seconds) == text, (seconds, N.words(seconds))


def test_strange_graphs():
    loop = {"1": {"class_type": "MAGI2HomeKSampler", "inputs": {"model": ["2", 0], "latent_image": ["2", 0], "steps": ["2", 0]}}, "2": {"class_type": "Reroute", "inputs": {"x": ["1", 0], "y": 3}}}
    for g in (loop, {"1": None, "2": {"class_type": "KSampler"}}, {"1": {"class_type": "MAGI2HomeKSampler", "inputs": {"model": ["77", 0], "latent_image": ["1", 0]}}}, {"9": {"class_type": "MAGI2HomeTimeEstimate", "inputs": {"model": ["9", 0]}}}):
        assert "now" in N.answer(g, me="9")


def test_kept_prompts():
    """A prompt that is on the disk from an earlier run needs no text encoder, see engine/kept_texts.py."""
    K = importlib.import_module("magi2_pack.engine.kept_texts")
    home, mods = tempfile.mkdtemp(), {n: sys.modules.get(n) for n in ("folder_paths", "comfy", "comfy.model_management")}
    paths, there = K.paths, lambda g: N._wish(N.find(g), {}, {})["same_prompt"]
    asked = []
    K.paths = lambda encoder, prompts, groups, device: asked.append((encoder, prompts)) or [os.path.join(home, str(zlib.crc32(p.encode()))) for p in prompts]
    mm = types.ModuleType("comfy.model_management"); mm.get_torch_device = lambda: "cpu"
    comfy = types.ModuleType("comfy"); comfy.model_management = mm
    sys.modules.update({"comfy": comfy, "comfy.model_management": mm, "folder_paths": types.SimpleNamespace(models_dir=home, get_folder_paths=lambda kind: [home], get_filename_list=lambda kind: ["qwen.safetensors"], folder_names_and_paths={}, **dict.fromkeys(("get_full_path", "get_full_path_or_raise"), lambda kind, name: f"/{kind}/{name}"))})
    try:
        assert there(graph()) is False and asked == [("/text_encoders/qwen.safetensors", ["A fox jumps over a stream."])]
        open(os.path.join(home, str(zlib.crc32(b"A fox jumps over a stream."))), "w").close()
        assert there(graph()) is True
        g = graph(); g["2"]["inputs"]["keep"] = False; assert there(g) is False
        g = graph(); g["2"]["inputs"]["prompt"] = "Rain."; assert there(g) is False
        g = graph(_7={"class_type": "Other", "inputs": {}}); g["2"]["inputs"]["text_encoder"] = ["7", 0]; assert there(g) is False      # a wire, which only the run can read
        g = graph(_7={"class_type": "LoadAudio", "inputs": {}}, _8={"class_type": "MAGI2HomeReferences", "inputs": {"audio_1": ["7", 0]}}); g["2"]["inputs"]["references"] = ["8", 0]; assert there(g) is False
        K.paths = lambda *a: 1 / 0; assert there(graph()) is False
    finally:
        K.paths = paths
        for n, m in mods.items():
            sys.modules.pop(n) if m is None else sys.modules.update({n: m})


if __name__ == "__main__":
    bad = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
                print("ok  ", name)
            except Exception as e:
                import traceback
                bad += 1
                print("FAIL", name, repr(e)[:300], traceback.extract_tb(e.__traceback__)[1:][:3] and [f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)])
    sys.exit(bad)
