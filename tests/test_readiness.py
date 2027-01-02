"""Run with python tests/test_readiness.py. Temporary ComfyUI inventory, real runtime resolvers."""
import importlib
import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
pack = types.ModuleType("readiness_pack")
pack.__path__ = [str(ROOT)]
sys.modules[pack.__name__] = pack
R = importlib.import_module("readiness_pack.engine.readiness")
E = importlib.import_module("readiness_pack.nodes_estimate")
N = R.N
LORA = R.download.FILES["lora"].name
CODES = [R.pieces._name(2, "experts.codes_" + tag) for tag in R.pieces.TAGS]
FIXED = R.one_size._name(2, "W_gate_up", "weight_s_rel")


def workflow(name="time_estimate"):
    return json.loads((ROOT / "workflows" / "api" / f"magi2_home_{name}_api.json").read_text())


def file(path, *keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: dict(shape=[1], dtype="U8", data_offsets=[i, i + 1]) for i, k in enumerate(keys or ["tensor"])}
    header = json.dumps(data).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(len(data)))
    return path


def rows(result):
    return {i["name"]: i for i in result["items"]}


class Readiness(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(N, "FRESH", 0.))              # the tests switch model folders without a pause
        self.enterContext(patch.object(N, "_known", {}))
        self.enterContext(patch.object(N, "_fitting", [None, None]))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "diffusion_models"
        self.extra = self.root / "extra"
        self.models.mkdir()
        self.extra.mkdir()

        def roots(kind):
            return [self.root / kind] + ([self.extra] if kind == "diffusion_models" else [])

        def names(kind):
            return [p.relative_to(d).as_posix() for d in roots(kind) for p in d.rglob("*.safetensors")]

        def resolve(kind, name):
            self.assertIn(name, names(kind))
            return next(str(d / name) for d in roots(kind) if (d / name).is_file())

        folders = types.SimpleNamespace(models_dir=self.root, get_folder_paths=roots, get_filename_list=names, get_full_path=resolve)
        self.enterContext(patch.dict(sys.modules, folder_paths=folders))

    def check(self, graph, sampler=None):
        result = R.check_files(graph, E.find(graph, sampler))
        self.assertNotIn(str(self.root), json.dumps(result))
        return result

    def install(self):
        file(self.models / N.MODEL, *CODES)
        file(self.root / "text_encoders" / N.QWEN)
        file(self.root / "vae" / R.WAN)
        with (self.root / "vae" / "ear_vae_44k.pyt").open("wb") as stream:
            stream.truncate(600_000_000)

    def test_defaults(self):
        self.assertEqual(self.check({}), dict(ready=None, items=[], max_bits=None))
        for name in ("time_estimate", "t2v", "ksampler", "generations"):
            result = self.check(workflow(name))
            self.assertFalse(result["ready"])
            self.assertEqual({i["name"]: i["gb"] for i in result["items"]}, {N.MODEL: 318, N.QWEN: 18.3, R.WAN: 1.4, R.EAR: .591})
            self.assertTrue(all(i["state"] == "missing" and i["url"].startswith("https://huggingface.co/") for i in result["items"]))

    def test_complete_and_partial(self):
        self.install()
        for name in ("time_estimate", "t2v", "ksampler", "generations"):
            self.assertTrue(self.check(workflow(name))["ready"])
        path = self.models / N.MODEL
        data = path.read_bytes()
        path.write_bytes(data[:-1])
        self.assertEqual(rows(self.check(workflow()))[N.MODEL]["state"], "incomplete")
        path.write_bytes(data)
        self.assertTrue(self.check(workflow())["ready"])

    def test_split(self):
        self.install()
        g = workflow()
        a, b, c = R.pieces.NAMES
        g["1"]["inputs"]["experts"] = a
        file(self.models / a, CODES[0])
        self.assertEqual(rows(self.check(g))[b]["state"], "missing")
        file(self.extra / b, CODES[1])
        file(self.root / "magi2" / N.TRUNK)
        result = self.check(g)
        self.assertTrue(result["ready"] and rows(result)[c]["optional"])
        self.assertEqual(result["max_bits"], 2)
        file(self.models / c, CODES[2])
        self.assertIsNone(self.check(g)["max_bits"])
        (self.models / c).write_bytes(b"")
        self.assertFalse(self.check(g)["ready"])

    def test_split_alternative(self):
        a, b, _ = R.pieces.NAMES
        file(self.models / a, CODES[0])
        file(self.extra / b, CODES[1])
        g = workflow()
        g["1"]["inputs"]["experts"] = N.MODEL
        self.assertEqual(rows(self.check(g))[N.MODEL]["state"], "missing")
        file(self.models / N.TRUNK)
        row = rows(self.check(g))[N.MODEL]
        self.assertEqual(row["state"], "alternative")
        self.assertIn(a, row["note"])
        with patch.object(N, "_instead", lambda name, reads=None: a if name == N.MODEL else None):      # the sampler takes the installed one by itself: test_find.py
            result = self.check(g)
        self.assertNotIn(N.MODEL, rows(result))
        self.assertIn(f"Instead of {N.MODEL}", rows(result)[a]["note"])

    def test_explicit_trunk_and_alternative(self):
        self.install()
        g = workflow()
        g["1"]["inputs"]["experts"] = N.MODEL
        g["1"]["inputs"]["trunk"] = N.TRUNK
        self.assertEqual(rows(self.check(g))[N.TRUNK]["state"], "alternative")
        file(self.models / N.TRUNK)
        self.assertTrue(self.check(g)["ready"])
        g["1"]["inputs"]["trunk"] = "auto"
        (self.models / N.MODEL).unlink()
        alt = "magi2_qtip_2bit.safetensors"
        (self.models / alt).symlink_to(file(self.root / "outside.safetensors", FIXED))
        result = self.check(g)
        self.assertFalse(result["ready"])
        self.assertEqual(rows(result)[N.MODEL]["state"], "alternative")
        self.assertIn(alt, rows(result)[N.MODEL]["note"])
        g["1"]["inputs"]["experts"] = alt
        self.assertTrue(self.check(g)["ready"])
        g["1"]["inputs"]["experts"] = N.AUTO
        self.assertIn("automatically", rows(self.check(g))[alt]["note"])

    def test_shards(self):
        self.install()
        folder = self.models / "magi2_w4a8_int"
        file(folder / "one.safetensors", FIXED)
        (folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict(a="one.safetensors", b="two.safetensors"))))
        g = workflow()
        g["1"]["inputs"]["experts"] = folder.name
        self.assertEqual(rows(self.check(g))[folder.name]["state"], "incomplete")
        file(folder / "two.safetensors")
        result = self.check(g)
        self.assertTrue(result["ready"])
        self.assertEqual(len(result["items"]), 4)

    def test_other_fixed_weights(self):
        """EntroPack and ConvRot, in one file and in parts, are weights that run: nobody is asked to check them."""
        self.install()
        g, stem = workflow(), FIXED.removesuffix("_s_rel").removesuffix(".weight")
        tag = json.dumps(dict(format="convrot_w4a4", convrot=True, convrot_groupsize=256)).encode()
        header = json.dumps({stem + ".comfy_quant": dict(shape=[len(tag)], dtype="U8", data_offsets=[0, len(tag)])}).encode()
        file(self.models / "entropack_2.3b_unified.safetensors", R.entropack._MARK)
        for name, first in (("entropack_2.3b", lambda p: file(p, R.entropack._MARK)), ("MAGI-2-INT4-ConvRot", lambda p: p.write_bytes(struct.pack("<Q", len(header)) + header + tag))):
            folder = self.models / name
            file(folder / "two.safetensors")
            first(folder / "one.safetensors")
            (folder / "model.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(format="magi2_entropack_v1") if "entro" in name else {}, weight_map=dict(a="one.safetensors", b="two.safetensors"))))
        for name in ("entropack_2.3b_unified.safetensors", "entropack_2.3b", "MAGI-2-INT4-ConvRot"):
            g["1"]["inputs"]["experts"] = name
            result = self.check(g)
            self.assertEqual((rows(result)[name]["state"], rows(result)[name]["note"], result["ready"]), ("ready", "", True), name)

    def test_scope_and_audio(self):
        g = workflow("lora_8_steps")
        g["20"] = dict(class_type="MAGI2HomeKSampler", inputs=dict(model=["1", 0], positive=["2", 0], latent_image=["3", 0]))
        self.assertEqual(set(rows(self.check(g, "20"))), {N.MODEL, N.QWEN})
        self.assertEqual(rows(self.check(g, "6"))[LORA]["gb"], .184)
        for name in ("guide_audio", "references"):
            g = {k: v for k, v in workflow(name).items() if v["class_type"] != "MAGI2HomeDecode"}
            if name == "references":
                g["3"]["inputs"]["video_sound"] = True
            self.assertEqual(rows(self.check(g))[R.EAR]["optional"], name == "references")
            if name == "references":
                g["3"]["inputs"]["video_sound"] = False
                self.assertNotIn(R.EAR, rows(self.check(g)))
                g["90"] = dict(class_type="LoadAudio", inputs=dict(audio="sound.wav"))
                g["3"]["inputs"]["refs.ref_2"] = ["90", 0]
                self.assertFalse(rows(self.check(g))[R.EAR]["optional"])

    def test_lora_and_text_alternative(self):
        self.install()
        g = workflow("lora_8_steps")
        g["6"]["inputs"]["model"] = g.pop("12")["inputs"]["model"]                                 # without the LoRA for the sound
        path = file(self.root / "magi2" / "loras" / LORA)
        g["5"]["inputs"]["lora_name"] = str(Path("magi2") / LORA)
        self.assertIsNone(self.check(g)["ready"])
        file(path, "block.layers.5.attention.linear_qkv.lora_A", "block.layers.5.attention.linear_qkv.lora_B")
        self.assertTrue(self.check(g)["ready"])
        g["2"]["inputs"]["text_encoder"] = "absent.safetensors"
        result = self.check(g)
        self.assertTrue(result["ready"])
        self.assertIn("absent.safetensors", rows(result)[N.QWEN]["note"])

    def test_no_graph_paths(self):
        g = workflow("lora_8_steps")
        outside = str(file(self.root / "private" / "secret.safetensors", *CODES))
        for node in g.values():
            for key in ("experts", "trunk", "lora_name", "text_encoder", "vae_name"):
                if key in node["inputs"]:
                    node["inputs"][key] = outside
        result = self.check(g)
        self.assertTrue(all(i["state"] == "missing" and i["url"] is None for i in result["items"] if i["name"] != R.EAR))
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("private", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
