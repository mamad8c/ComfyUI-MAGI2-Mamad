"""The note in every example workflow names the version it needs, and the workflow uses nothing newer. tests/inputs.json says which version brought which node, input and choice.

python tests/test_workflows.py                    workflows against the list
python tests/test_workflows.py COMFYUI            and the list against the nodes, loaded by the ComfyUI in this folder
python tests/test_workflows.py COMFYUI 2.7.0      after a change: adds what is new to the list, as new in 2.7.0, and writes the needed version into the notes"""
import inspect, json, re, sys
from pathlib import Path

ROOT, OURS = Path(__file__).resolve().parent.parent, "MAGI2Home"
LIST = Path(__file__).with_name("inputs.json")
NOTE = re.compile(r"Needs version (\d+\.\d+\.\d+) of these nodes")
COMFYUIS = "sampler_name", "scheduler"                                # their choices are ComfyUI's
number = lambda version: tuple(map(int, version.split(".")))


def loaded(folder):
    """Our nodes, loaded by the real ComfyUI"""
    import asyncio, logging, os, tempfile
    base = Path(tempfile.mkdtemp())
    for name in ("custom_nodes", "input", "output", "temp", "user", "models"):
        (base / name).mkdir()
    (base / "custom_nodes/ComfyUI-MAGI2-Mamad").symlink_to(ROOT)
    os.chdir(folder); sys.path[0] = folder; sys.argv = ["main.py", "--cpu", "--base-directory", str(base), "--disable-auto-launch"]
    import comfy.options; comfy.options.enable_args_parsing()
    loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
    import nodes, server
    from app.assets.manager import default_asset_manager
    server.PromptServer(loop, default_asset_manager()); logging.disable(logging.CRITICAL)
    loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=True, init_api_nodes=False))
    result = {node: c for node, c in nodes.NODE_CLASS_MAPPINGS.items() if node.startswith(OURS)}
    assert len(result) > 15, f"only {len(result)} nodes were loaded"
    return result


def described(ours):
    """Node -> its inputs and choices, as "name" and "name=choice". Names of files are left out: they depend on the PC."""
    result = {}
    for node, c in ours.items():
        result[node] = names = []
        for part in ("required", "optional"):
            for name, (kind, *more) in (c.INPUT_TYPES().get(part) or {}).items():
                choices = kind if isinstance(kind, (list, tuple)) else more[0].get("options", ()) if kind == "COMBO" else ()
                names += [name, *(f"{name}={x}" for x in choices if name not in COMFYUIS and not re.search(r"\.[a-z]\w+$", str(x)))]
    return result


# Inputs that came later than their node: the value with which an older workflow gives the same clip, if it isn't 0, off or empty
SAME = {"upscaler": "pixels", "detail": "all", "leave_out": .5, "scenes": 1, "first_step": 1, "last_step": 10000, "sound_strength": "same", "sound_when": "with the picture", "keep": True, "keep_experts": "all", "top_k": "8", "keep_ram": True, "resume": True,
        "trunk_from_ssd": "auto", "waiting_tokens": -1, "show_settings": "off", "memory_until": 1, "end_percent": 1., "decoding": "same as before", "convert": "off", "format": "our nodes", "one_step_lora": "auto", "refine": True, "where": "after", "also": "nothing",
        **dict.fromkeys(("shot", "camera_moves", "light", "look", "sound"), "as written")}
SAME["encoder"] = "processor"                                               # of Save Clip, since 2.9.0
SAME["negative_strength"], SAME["negative_from"] = 2.5, .25                                               # nothing without a text in negative, which is empty
SAME["strength"], SAME["sound"] = (.85, 1.), ("as written", "keep")                                        # of Camera Move, for its output `latent`, which came with them; 1 in New Sound: the whole sound is made anew, as before
ANNOUNCED = {"memory_noise": .08}                                     # changes older clips on purpose, says the changelog of 2.8.1
UNUSED = {"stills_each", "still_words"}                               # mean nothing until stills_first is switched on, which is off
FILLED = {"MAGI2HomeSmallSteps.upscaler": ("pixels", None), **{f"MAGI2HomeTextEncode{x}.convert": ("off", "off") for x in ("", "Several")}}           # page: web/download.js, in a workflow from before 2.7.0; web/continued.js, if one of its texts would change. API: small_node.py takes None as pixels


def as_before(ours, since):
    """What would change a workflow of an earlier version, from tests/inputs.json: a page saves the values of a node as a row without names, so a new input stands behind all older ones.
    What the old file lacks gets the default of the page or what web/continued.js fills in, and in a file for the API the default of the function. Both must be the way it was."""
    filled = dict(re.findall(r'(\w+): ("[^"]*"|[\d.]+|true|false)', re.search(r"const BEFORE = \{(.*?)\}", (ROOT / "web/continued.js").read_text("utf-8"))[1]))
    pages = re.search(r"!\[(.*?)\]\.includes\(node\.comfyClass\)", (ROOT / "web/continued.js").read_text("utf-8"))[1]
    for node, known in since.items():
        if node not in ours:
            yield f"{node} is gone: workflows that have it cannot run"
            continue
        c, row = ours[node], []
        inputs = {name: (part, kind, more[0] if more else {}) for part, some in c.INPUT_TYPES().items() if part in ("required", "optional") for name, (kind, *more) in some.items()}
        yield from (f"{node}.{x} is gone: workflows that have it cannot run" for x in known if x and "=" not in x and x not in inputs)
        given = {name: p.default for name, p in inspect.signature(getattr(c, "execute", None) or getattr(c, c.FUNCTION)).parameters.items()}
        for name, (part, kind, options) in inputs.items():
            choices = kind if isinstance(kind, (list, tuple)) else options.get("options", ()) if kind == "COMBO" else ()
            if choices and name not in COMFYUIS:
                yield from (f"{node}.{x} is gone: workflows that have it cannot run" for x in known if x.startswith(name + "=") and x not in {f"{name}={y}" for y in choices} and not re.search(r"\.[a-z]\w+$", x))          # a file that isn't there may still be chosen
            version, widget = known.get(name, "the next one"), choices or kind in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMFY_DYNAMICCOMBO_V3") and not options.get("forceInput")
            row += [name] if widget else []
            if version == known[""]:
                continue
            if part == "required":
                yield f"{node}.{name} is new and required: files for the API from before {version} cannot run"
                continue
            if not widget or kind == "COMFY_DYNAMICCOMBO_V3" or name in UNUSED:
                continue
            page, api = options.get("default", choices[0] if choices else None), given.get(name)
            page, api = json.loads(filled[name]) if name in filled and node in pages else page, api[0] if isinstance(api, tuple) else api
            if f"{node}.{name}" in FILLED:
                page, api = FILLED[f"{node}.{name}"][0], SAME[name] if api is FILLED[f"{node}.{name}"][1] else api
            for where, value in (("on the page", page), ("in a file for the API", api)):
                same = SAME.get(name)
                if value and value not in (*(same if isinstance(same, tuple) else (same,)), ANNOUNCED.get(name)):
                    yield f"{node}.{name}: a workflow from before {version} gets {value!r} {where}. Fill in the old way (BEFORE in web/continued.js, the default of the function), or add {value!r} to SAME above if the clip stays the same"
        then = [x for x in known if x in row]                         # in the order in which they came
        if row[:len(then)] != then:
            yield f"{node}: its values were saved in the order {', '.join(then)}, but now it reads them as {', '.join(row)}"


def flows():
    """name, path and content of the workflow, content of its version for the API"""
    paths = sorted((ROOT / "workflows").glob("*.json"))
    assert [p.stem + "_api" for p in paths] == sorted(p.stem for p in (ROOT / "workflows/api").glob("*.json")), "a workflow is missing in workflows or in workflows/api"
    return [(p.stem, p, *(json.loads(q.read_text("utf-8")) for q in (p, p.parent / f"api/{p.stem}_api.json"))) for p in paths]


def needed(api, since):
    """The version that this workflow needs, and what in it is that new"""
    uses = {}
    for x in api.values():
        node = x["class_type"]
        if node.startswith(OURS):
            assert node in since, f"{node} is not in inputs.json"
            for name, value in x["inputs"].items():
                name = name.split(".")[0]                            # prompts.prompt_1 belongs to the input that grows, prompts
                assert name in since[node], f"{node} has no input {name}"
                for what in (name, f"{name}={value}"):
                    uses.setdefault(max(since[node][""], since[node].get(what, "0.0.0"), key=number), set()).add(f"{node}.{what}")
    newest = max(uses, key=number)
    return newest, sorted(uses[newest])


def read_list():
    """node -> input or choice -> version. "" is the node itself."""
    return {node: {"": min(versions, key=number), **{x: v for v, some in versions.items() for x in some}} for node, versions in json.loads(LIST.read_text("utf-8")).items()}


def twins(flow, api):
    """Where the version for the API has another node or wire than the workflow, and a Create Video whose fps can differ from the clip's without a note"""
    nodes, links, wrong = {x["id"]: x for x in flow["nodes"]}, {l[0]: l for l in flow["links"]}, []
    for i, x in nodes.items():
        if x["type"] in ("MarkdownNote", "Reroute") or x["mode"]:
            continue
        twin = api.get(str(i), {"class_type": "nothing", "inputs": {}})
        if twin["class_type"] != x["type"]:
            wrong.append(f"node {i} is {x['type']}, in workflows/api {twin['class_type']}")
            continue
        for y in x["inputs"]:
            l, there = links.get(y["link"]), twin["inputs"].get(y["name"])
            while l and nodes[l[1]]["type"] == "Reroute":
                l = links.get(nodes[l[1]]["inputs"][0]["link"])
            here = [str(l[1]), l[2]] if l and not nodes[l[1]]["mode"] else None
            if here != (there if isinstance(there, list) else None):
                wrong.append(f"{x['type']}.{y['name']} comes from {here}, in workflows/api from {there}")
        if x["type"] == "CreateVideo" and not isinstance(twin["inputs"]["fps"], list) and not any(n["type"] == "MarkdownNote" and n.get("title") == "fps" for n in nodes.values()):
            wrong.append("fps of Create Video is not connected, and no note beside it says so")
    return wrong


LATER = {"magi2_home_edit_picture": "2.9.12", "magi2_home_pictures": "2.9.12"}          # an example that needs more than its nodes: buttons that its note speaks of, or a size that came right later. name -> version
SAVED = {"MAGI2HomeContinue": 14, "MAGI2HomeScenes": 17, "MAGI2HomeDecode": 7, "MAGI2HomeSmallSteps": 5, "MAGI2HomeEncodeReferences": 9}          # values of the nodes in web/continued.js when they are saved today


def old_ways():
    """Examples and blueprints with a node that was saved without its newest settings. web/continued.js gives it the old ones, so who starts from it would never get the new way."""
    for path in sorted((*(ROOT / "workflows").glob("*.json"), *(ROOT / "subgraphs").glob("*.json"))):
        flow = json.loads(path.read_text("utf-8"))
        for x in (x for graph in (flow, *flow.get("definitions", {}).get("subgraphs", [])) for x in graph["nodes"]):
            if len(x.get("widgets_values") or ()) < SAVED.get(x["type"], 0):
                yield f"{path.name}: {x['type']} has {len(x['widgets_values'])} of {SAVED[x['type']]} values and gets the old way"


def check(real=None, ours=None):
    since, wrong = read_list(), [*old_ways()]
    wrong += as_before(ours, since) if ours else []
    for node, names in (real or {}).items():
        new = [x for x in names if x not in since.get(node, {})]
        wrong += [f"{node}: {', '.join(new)} not in tests/inputs.json. Run this test with ComfyUI's folder and the number of the next version"] if new else []
    for name, _, flow, api in flows():
        if any("widgets_values_named" in x for x in flow["nodes"]):
            wrong.append(f"{name}: has widgets_values_named, a second copy of the values that ComfyUI believes first and nobody keeps up to date")
        notes = [str(x["widgets_values"][0]) for x in flow["nodes"] if x["type"] == "MarkdownNote"]
        says, (version, why) = [v for text in notes for v in NOTE.findall(text)], needed(api, since)
        ours = lambda some: sorted((str(i), kind) for i, kind in some if kind.startswith(OURS))
        if says != [LATER.get(name, version)]:
            wrong.append(f"{name}: needs {version} because of {', '.join(why)[:200]}, its note says {' and '.join(says) or 'nothing'}")
        wrong += [f"{name}: {x}" for x in twins(flow, api)]
        if not set(ours((i, x["class_type"]) for i, x in api.items())) <= set(ours((x["id"], x["type"]) for x in flow["nodes"])):
            wrong.append(f"{name}: other nodes than in workflows/api")
    return wrong


def write(real, version):
    known = json.loads(LIST.read_text("utf-8")) if LIST.exists() else {}
    for node, names in real.items():
        old = {x for some in known.get(node, {}).values() for x in some}
        new = [x for x in names if x not in old]
        if new:
            known.setdefault(node, {}).setdefault(version, []).extend(new)
            print("new:", node, ", ".join(new))
    row = lambda versions: "{" + ",\n  ".join(f"{json.dumps(v)}: {json.dumps(some)}" for v, some in versions.items()) + "}"
    LIST.write_text("{\n" + ",\n".join(f" {json.dumps(node)}: {row(versions)}" for node, versions in known.items()) + "\n}\n", "utf-8")
    since = read_list()
    for name, path, flow, api in flows():
        for x in flow["nodes"]:
            if x["type"] == "MarkdownNote" and NOTE.search(x["widgets_values"][0]):
                text = NOTE.sub(f"Needs version {LATER.get(name, needed(api, since)[0])} of these nodes", x["widgets_values"][0])
                if text != x["widgets_values"][0]:
                    x["widgets_values"][0] = text
                    path.write_text(json.dumps(flow, indent=1, ensure_ascii=False), "utf-8")
                    print("Another version, so say in its note what is new:", name)


if __name__ == "__main__":
    folder, version = [*sys.argv[1:], None, None][:2]                 # ComfyUI gets arguments of its own
    ours = loaded(str(Path(folder).resolve())) if folder else None
    real = described(ours) if ours else None
    if version:
        write(real, version)
    wrong = check(real, ours)
    print("\n".join(wrong) or "all right")
    sys.exit(bool(wrong))
