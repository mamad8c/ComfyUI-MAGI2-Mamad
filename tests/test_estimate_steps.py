"""Offline sampler-to-step parity checks. Run with python tests/test_estimate_steps.py."""
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
pack = types.ModuleType("step_pack")
pack.__path__ = [str(ROOT)]
sys.modules[pack.__name__] = pack
from step_pack import nodes_estimate as N
from step_pack.engine import estimate as E
from step_pack.engine import lora, steps, when

PC = dict(card="RTX 5090", card_free_gb=32., ram_free_gb=100., ssd_gb_s=10.)


def graph(name):
    """An example, without the LoRA for the sound beside its LoRA for the picture: the numbers here are those of one LoRA"""
    g = json.loads((ROOT / "workflows" / "api" / f"magi2_home_{name}_api.json").read_text())
    beside = {k: n["inputs"]["model"] for k, n in g.items() if n["inputs"].get("sound_when") == "beside the picture"}
    for node in g.values():
        if node["inputs"].get("model", [None])[0] in beside:
            node["inputs"]["model"] = beside[node["inputs"]["model"][0]]
    return g


def wish(g):
    with patch.object(N, "_tokens", return_value=126):
        return N._wish(N.find(g), {}, {})


def plan(clip):
    with patch.object(E.S, "free_ram_gb", return_value=100.):
        return E.estimate({"clip": clip, "pc": PC})["plan"]


def test_lora():
    g = graph("lora_8_steps")
    assert plan(wish(g))["bits"] == [1, 1.58, 1.58, 1.58, 2, 2, 2, 2]             # the LoRA works from step 5 on
    g["5"]["inputs"]["first_step"] = 1
    assert plan(wish(g))["bits"] == [2] * 8
    g["5"]["inputs"].update(first_step=4, last_step=5, skip_layers="0-1,39")
    with patch.object(N, "_lora", return_value=None) as header:
        clip = wish(g)
    assert header.call_args.args[-1] == (0, 1, 39)
    assert clip["loras"][0]["matrices"] == 148
    c = E.read_clip(clip)
    assert c.least == [1, 1, 1, 2, 2, 1, 1, 1]
    result = plan(clip)
    assert result["bits"] == [1, 1.58, 1.58, 2, 2, 1.58, 1.58, 1.58]
    assert [(r["first"], r["last"], r["loras"]) for r in result["spans"]] == [(1, 1, []), (2, 3, []), (4, 5, [1]), (6, 8, [])]
    assert ".safetensors" not in json.dumps(result) and "provisional" in result
    assert plan(dict(clip, bits="1.58*8"))["bits"] == [1.58] * 8
    assert plan(dict(clip, bits="1.58*8", min_bits=2))["bits"] == [2] * 8
    assert plan(dict(clip, bits="4*8", max_bits=2))["bits"] == [2] * 8
    assert plan(dict(clip, weights="qtip"))["bits"] == [2] * 8
    with patch.object(E.S, "free_ram_gb", return_value=100.):
        pc = E.read_pc(PC)[1]
    p = E.plan(c, pc)
    no_lora = E.read_clip(dict(clip, loras=0))
    assert [E.work(c, pc, p, i) > E.work(no_lora, pc, p, i) for i in range(8)] == [False, False, False, True, True, False, False, False]


def test_second_lora():
    """A LoRA that starts later leaves the steps before it as they are if one for few steps works there already."""
    g = graph("lora_8_steps")
    first, second = g["5"]["inputs"], dict(g["5"]["inputs"], model=["5", 0], lora_name="style.safetensors", first_step=6)
    g["55"], g["6"]["inputs"]["model"] = dict(class_type="MAGI2HomeLoadLoRA", inputs=second), ["55", 0]
    short = lambda **more: first.update({"first_step": 1, **more}) or wish(g)["short"]
    assert [short(), short(end_percent=.5), short(end_percent=1.), short(lora_name="another.safetensors"), short(lora_name="style.safetensors")] == [0, 5, 0, 5, 0]
    assert [short(first_step=5), short(lora_name=second["lora_name"], last_step=5), short(lora_name="turbo.safetensors", last_step=4)] == [5, 0, 5]


def test_sound_only_lora():
    g = graph("references_lora_prompts")
    load = g["23"]["inputs"]
    load.update(strength_model=0., sound_strength="0.8", first_step=5)
    with patch.object(N, "_media", return_value=None), patch.object(N, "_lora_path", return_value=""), \
            patch.object(N, "_lora", return_value=dict(rank=32, matrices=152)) as header:
        clip = wish(g)
        header.assert_called_once_with("", .8, (0, 1))
        spec = lora.spec_of("", 0., "0.8", first=5)
        c = E.read_clip(clip)
        assert c.short == when.short_steps([spec]) == 0                                    # the picture's steps and bits stay as without it
        assert tuple(c.levels) == steps.schedule(8)[0]
        assert c.least == E.S.least_bits(None, c.levels, [spec]) == [1] * 8
        result = plan(clip)
        assert result["bits"] == [1] + [1.58] * 7
        assert [(r["first"], r["last"]) for r in result["spans"] if r["loras"]] == [(5, 8)]
        header.reset_mock()
        for sound in ("same", "", "0", "0,0", None):
            load["sound_strength"] = sound
            off = E.read_clip(wish(g))
            assert not off.loras and not off.short and off.least == [1] * 8
        header.assert_not_called()
        load["sound_strength"] = "-0,8"
        assert wish(g)["loras"][0]["strength"] == -.8
        load.update(strength_model=.4, sound_strength="0")
        assert wish(g)["loras"][0]["strength"] == .4
        load["sound_strength"] = "invalid"
        assert wish(g)["provisional"]
        g["dynamic"] = dict(class_type="Maths", inputs=dict(a=1, b=2))
        for slot in ("sound_strength", "strength_model"):
            load.update(strength_model=0., sound_strength="same")
            load[slot] = ["dynamic", 0]
            dynamic = wish(g)
            assert dynamic["provisional"] and dynamic["short"] == 4
        native = graph("ksampler")
        load.update(model=["2", 0], strength_model=0., sound_strength="0.8")
        native["23"] = dict(class_type="MAGI2HomeLoadLoRAModel", inputs=load)
        native["5"]["inputs"]["model"] = ["23", 0]
        assert wish(native)["loras"] and not wish(native)["short"]
        load.update(strength_model=.4)
        assert wish(native)["short"] == 4
        load.update(strength_model=0.)
        load["sound_strength"] = "0"
        assert not wish(native).get("loras")


def test_advanced():
    g = graph("30_seconds")
    rows = plan(wish(g))["spans"]
    assert [(r["first"], r["last"], r["width"], r["height"], r["attention"]) for r in rows] == [
        (1, 1, 640, 368, "full"), (2, 6, 960, 544, "mamad"), (7, 8, 1280, 720, "mamad")]
    sampler = g["6"]["inputs"]
    sampler.update(sampler_name="heun", cfg=3., video_shift=5., audio_shift=2.)
    clip = wish(g)
    assert clip["video_shift"] == 5 and clip["audio_shift"] == 2 and clip.get("cfg", 1) == 1
    result = plan(clip)
    assert result["bits"] == [1.58] * 15
    assert [(r["pass"], r["attention"]) for r in result["spans"][:2]] == [(1, "full"), (2, "mamad")]
    assert {r["width"] for r in result["spans"]} == {960, 1280}
    assert plan(dict(clip, bits="1*2+2*6"))["bits"] == [1] * 3 + [2] * 12
    g["15"] = dict(class_type="MAGI2HomeAttention", inputs=dict(method="full", model=sampler["model"]))
    sampler.update(model=["15", 0], sampler_name="euler", bits="auto", start_at_step=4, add_noise="disable")
    g["5"]["inputs"].update(first_step=4, last_step=5)
    result = plan(wish(g))
    assert [(r["first"], r["last"], r["loras"]) for r in result["spans"]] == [(5, 5, [1]), (6, 8, [])]
    assert all(r["attention"] == "full" and r["width"] == 1280 for r in result["spans"])


def test_custom():
    g = graph("custom_sampler")
    g["8"]["inputs"].update(scheduler="karras", steps=5)
    g["7"]["inputs"].update(sampler_name="heun")
    clip = wish(g)
    assert clip["scheduler"] == "karras" and clip["sampler"] == "heun"
    assert len(plan(clip)["bits"]) == 9 and "provisional" in plan(clip)
    assert all(r["attention"] == "full" for r in plan(dict(clip, attention=dict(method="spark", first_step=1), piece=8192))["spans"])


def test_lora_sets():
    """A LoRA file with a set that is made for few, long steps: counted where the run uses it, not in 16 steps."""
    import os
    import tempfile
    import torch
    from safetensors.torch import save_file
    g, path = graph("lora_8_steps"), os.path.join(tempfile.mkdtemp(), "two.safetensors")
    save_file({f"{start}block.layers.7.mlp.shared_down_proj.lora_{part}": x for start in ("early.", "") for part, x in (("A", torch.ones(8, 2048)), ("B", torch.ones(6144, 8)))}, path,
              metadata=dict(lora_sets=json.dumps([{"prefix": "early.", "from": 1, "to": .906, "most_steps": 4}, {"prefix": "", "from": .906, "to": 0}])))
    g["5"]["inputs"].update(strength_model=0., sound_strength="1", sound_when="beside the picture", skip_layers="", first_step=1)
    with patch.object(N, "_lora_path", return_value=path):
        for n, early in ((8, [(0,)] * 4), (16, [()] * 7)):
            g["6"]["inputs"]["steps"] = n
            assert E.read_clip(wish(g)).active == early + [(1,)] * (n - len(early)), n


if __name__ == "__main__":
    test_lora()
    test_lora_sets()
    test_second_lora()
    test_sound_only_lora()
    test_advanced()
    test_custom()
    print("ok   step plans")
