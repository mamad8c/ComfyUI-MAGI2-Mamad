"""The download: broken connections, wrong bytes, servers without ranges, stop and go on, a full disk, two at once, finished files, names that aren't on the list, what is proposed,
and that the example workflows link to the same files. A small server on this PC stands for Hugging Face. python tests/test_download.py"""
import asyncio, hashlib, http.server, importlib, json, logging, os, random, re, shutil, sys, tempfile, threading, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack
D = importlib.import_module("magi2_pack.engine.download")
REAL, D.NOTE, D.BLOCK, D.PIECE = dict(D.FILES), .05, 4 << 10, 64 << 10
logging.disable(logging.CRITICAL)
home, data = Path(tempfile.mkdtemp()), {}
mode, asked = types.SimpleNamespace(), []


def reset(**k):
    asked.clear(); vars(mode).clear()
    vars(mode).update(dict(ranges=True, breaks=0, wrong=0, slow=0, code=0, codes=0, expires=0, size=None), **k)


class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        asked.append((self.path, self.headers.get("Range")))
        if mode.codes:
            mode.codes -= 1; self.send_response(mode.code); self.send_header("Content-Length", "0"); self.end_headers(); return
        if "/resolve/" in self.path:                                  # as Hugging Face: on to another address
            self.send_response(302); self.send_header("Location", f"/cdn/{time.monotonic()}/{self.path.split('/resolve/')[1].split('/', 1)[1]}"); self.send_header("Content-Length", "0"); self.end_headers(); return
        _, _, when, name = self.path.split("/", 3)
        if mode.expires and time.monotonic() - float(when) > mode.expires:
            self.send_response(403); self.send_header("Content-Length", "0"); self.end_headers(); return
        body, asks = data[name], re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range") or "")
        a, b = (int(asks[1]), int(asks[2]) + 1) if asks and mode.ranges else (0, len(body))
        self.send_response(206 if asks and mode.ranges else 200); self.send_header("Content-Length", str(b - a))
        if asks and mode.ranges: self.send_header("Content-Range", f"bytes {a}-{b - 1}/{mode.size or len(body)}")
        self.end_headers()
        part = bytearray(body[a:b])
        if mode.wrong: mode.wrong -= 1; part[len(part) // 2] ^= 1
        for at in range(0, len(part), 8 << 10):
            if mode.breaks and at: mode.breaks -= 1; self.close_connection = True; return
            if mode.slow: time.sleep(mode.slow)
            try: self.wfile.write(part[at:at + (8 << 10)])
            except OSError: self.close_connection = True; return


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/"        # a mirror
os.environ["NO_PROXY"] = "127.0.0.1"
for i, (key, f) in enumerate(REAL.items()):                           # the real list with small contents
    if f.cut: continue                                                # they come from the same file as "mix": see tests/test_partial.py
    data[f.path] = random.Random(i).randbytes(900_000 if f.kind == "diffusion_models" else 150_001)
    D.FILES[key] = f._replace(size=len(data[f.path]), sha=hashlib.sha256(data[f.path]).hexdigest())
F, n = D.FILES["mix"], 0


def fresh():
    global n
    n += 1; return str(home / str(n) / "diffusion_models")


def part(folder, key="mix", stop=None, broken=()): return D.Part(D.FILES[key], folder, stop or threading.Event(), broken)
def right(folder, key="mix"): return (Path(folder) / D.FILES[key].name).read_bytes() == data[D.FILES[key].path] and os.listdir(folder) == [D.FILES[key].name]


def fails(work, *words):
    try: work()
    except D.Failed as e:
        assert all(w in str(e) for w in words), e
        return str(e)
    raise AssertionError("it did not fail")


def until(what):
    end = time.monotonic() + 20
    while not what():
        assert time.monotonic() < end, "too slow"; time.sleep(.01)


try:
    # ---- one file
    reset(); a = fresh(); part(a).get(); assert right(a) and sum("/resolve/" in p for p, _ in asked) <= D.CONNECTIONS < len(asked)
    reset(); part(a).get(); assert not asked                                                                             # finished files are never fetched again
    reset(breaks=9); a = fresh(); part(a).get(); assert right(a) and not mode.breaks
    reset(code=503, codes=5); a = fresh(); part(a).get(); assert right(a)
    reset(expires=.4, slow=.03); a = fresh(); part(a).get(); assert right(a)                                            # addresses that run out
    print("a file arrives whole, also over broken connections, busy servers and addresses that run out")

    reset(ranges=False); a = fresh(); part(a).get(); assert right(a) and (asked[-1][1] is None)
    reset(ranges=False, breaks=2); a = fresh(); part(a).get(); assert right(a)
    reset(ranges=False, breaks=1); a = fresh(); p = part(a)
    def later():
        if p.plain: mode.ranges = True                                                                                   # it sent whole files for a moment
    p.get(later); assert right(a) and sum(r is None for q, r in asked if "/cdn/" in q) == 1, "from the first byte again"
    reset(ranges=False); a = fresh(); part(a, "sound").get(); assert right(a, "sound")
    print("a server without ranges")

    reset(wrong=1); a = fresh(); part(a).get(); assert right(a) and len(asked) > 2 * F.size / D.PIECE                    # everything comes again
    reset(wrong=10**6); a = fresh(); fails(part(a).get, "damaged"); assert not (Path(a) / F.name).exists() and D._begun(F, a) == 0
    reset(size=5); a = fresh(); fails(part(a).get, "another", "5 bytes"); assert not (Path(a) / F.name).exists()
    reset(code=404, codes=10**6); a = fresh(); fails(part(a).get, "404", F.name)
    print("wrong bytes never get the name of the file")

    # ---- stop and go on
    reset(slow=.02); a = fresh(); stop = threading.Event(); p = part(a, stop=stop); t = threading.Thread(target=lambda: fails_stopped.append(stopped(p))); fails_stopped = []

    def stopped(p):
        try: p.get()
        except D.Stopped: return True
    t.start(); until(lambda: p.done > 300_000); stop.set(); t.join(5); assert fails_stopped == [True]
    begun = D._begun(F, a); assert 300_000 <= begun < F.size and not (Path(a) / F.name).exists()
    reset(); p = part(a); p.get(); assert right(a)
    got = sum(int(r.split("-")[1]) + 1 - int(r[6:].split("-")[0]) for q, r in asked if "/cdn/" in q); assert got <= F.size - begun, (got, begun)       # only the rest

    def half(folder):
        """A download that broke off in the middle"""
        reset(slow=.02); stop = threading.Event(); p = part(folder, stop=stop); t = threading.Thread(target=stopped, args=(p,)); t.start(); until(lambda: p.done > 300_000); stop.set(); t.join(5); reset()
    a = fresh(); half(a); note = Path(a, F.name + ".part.json"); q = json.loads(note.read_text()); first = next(i for i, (n_, _) in enumerate(q["pieces"]) if n_)
    with open(Path(a, F.name + ".part"), "r+b") as f: f.seek(first * D.PIECE); f.write(b"damaged!")                       # by the disk
    part(a).get(); assert right(a) and sum("/cdn/" in q_ for q_, _ in asked) < 2 * F.size / D.PIECE                        # only this piece comes again
    a = fresh(); half(a); Path(a, F.name + ".part.json").write_text("{"); part(a).get(); assert right(a)                 # a note that cannot be read
    a = fresh(); half(a); os.truncate(Path(a, F.name + ".part"), 100); part(a).get(); assert right(a)
    a = fresh(); os.makedirs(a); Path(a, F.name + ".part").write_bytes(b"x" * (F.size + 5000)); part(a).get(); assert right(a)                   # somebody else's .part
    print("stop and go on: only the rest is fetched, and only what is damaged comes again")

    # ---- what is there already
    def safetensors(path, share=1.):
        head = json.dumps({"x": {"dtype": "U8", "shape": [1000], "data_offsets": [0, 1000]}}).encode(); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((len(head).to_bytes(8, "little") + head + b"y" * 1000)[:int((8 + len(head) + 1000) * share)])
    a = fresh(); mine = Path(a, F.name); safetensors(mine); old = mine.read_bytes(); fails(part(a).get, "another version"); assert mine.read_bytes() == old
    safetensors(mine, .5); part(a).get(); assert right(a)                                                                # cut off: replaced when the new one is whole
    a = fresh(); mine = Path(a, F.name); os.makedirs(a); mine.write_bytes(bytes(F.size)); reset(); part(a).get(); assert not asked
    part(a, broken={str(mine)}).get(); assert right(a)                                                                   # its size is reserved, but it is empty
    a = fresh(); mine = Path(a, F.name); os.makedirs(a); mine.write_bytes(bytes(F.size)); Path(a, F.name + ".aria2").touch(); reset(); assert not D.whole(str(mine), F.size); part(a).get(); assert right(a) and D.whole(str(mine), F.size); reset(); part(a).get(); assert not asked
    if os.name != "nt":
        a = fresh(); os.makedirs(a); os.symlink(home / "unplugged" / F.name, Path(a, F.name)); fails(part(a).get, "leads nowhere"); assert os.path.islink(Path(a, F.name))
    print("complete files stay untouched")

    # ---- two at once, a full disk
    reset(slow=.3); a = fresh(); p = part(a); t = threading.Thread(target=p.get); t.start(); until(lambda: p.done > 100_000)
    fails(part(a).get, "Another program"); mode.slow = 0; t.join(); assert right(a)
    reset(slow=.3); a = fresh(); p = part(a); t = threading.Thread(target=p.get); t.start(); until(lambda: p.done > 50_000)
    for _ in range(3): fails(part(a).get, "Another program")                                                             # each time: the first refusal doesn't open the door
    mode.slow = 0; t.join(); assert right(a)
    a = fresh(); p = part(a); put = open; reset(slow=.05)

    def no_note(path, how="r", *b, **k):
        if str(path).endswith(".json.new") and p.done: raise OSError(28, "No space left on device")
        return put(path, how, *b, **k)
    D.open = no_note; fails(p.get, "The disk is full"); del D.open
    assert p._over(), "the connections go on writing after the error"
    reset(); part(a).get(); assert right(a)
    class Large(OSError): errno = 27
    assert "FAT32" in str(p._disk_error(Large()))
    a = fresh(); p = part(a)

    class Full:
        def __init__(self, f): self.f = f
        def __enter__(self): return self
        def __exit__(self, *a): self.f.close()
        def seek(self, *a): return self.f.seek(*a)
        def write(self, x): raise OSError(28, "No space left on device")
    D.open = lambda path, how="r", *b, **k: Full(put(path, how, *b, **k)) if k.get("buffering") == 0 and "+" in how else put(path, how, *b, **k)
    fails(p.get, "The disk is full", "Free"); del D.open; part(a).get(); assert right(a)
    print("two at once, a full disk")

    # ---- what is proposed
    D.FILES.update(REAL); free = {}
    D._disk = lambda folder: next((d, f) for d, f in free.items() if folder.startswith(d))
    root = str(home / "pc"); kinds = "diffusion_models", "text_encoders", "vae", "loras", "magi2"
    pc = lambda *have, more=(), speed=None, **k: dict(have=set(have), broken=set(), speed=lambda folder: speed, folders={kind: [f"{root}/{kind}", *(more if kind == "diffusion_models" else ())] for kind in kinds})
    for space, speed in ((900, 7.2), (297, 6.5), (296, 20), (900, 6.4), (900, None), (900, 0)):      # 4 bits, if there is room and the SSD is fast. Both are on top
        free[root] = space * 10**9; plan, got = D.survey(pc(speed=speed)); assert got["weights"] == ("w4a8" if space != 296 and (speed or 0) >= 6.5 else "mix") and got["lack"] == 0 and len(plan) == 4, (space, speed, got["weights"])
        assert [(c["key"], c["fits"]) for c in got["choices"] if c["top"]] == [("w4a8", space != 296), ("mix", True)] == [(c["key"], c["fits"]) for c in got["choices"][:2]]
    asked_for = []; D.survey({**pc("weights"), "speed": asked_for.append}); D.survey({**pc(), "speed": asked_for.append}, weights="w4a8"); D.survey({**pc(), "speed": asked_for.append}); assert asked_for == [f"{root}/diffusion_models"]      # the SSD is tested only for the choice
    for space in 900, 341, 160, 135:                                 # an SSD whose speed nobody knows: the smallest one, however much room there is
        free[root] = space * 10**9; plan, got = D.survey(pc()); assert got["weights"] == "mix" and got["lack"] == 0 and len(plan) == 4, (space, got["weights"], got["lack"])
    assert got["why"] == "By Alissonerdx. Some fine detail is lost." and got["need"] == 113111058024 + 18253926187 + 1409400960 + 591453838 and [c["key"] for c in got["choices"] if c["fits"]] == ["mix", "mix_75", "mix_50"]
    free[root] = 100 * 10**9; _, got = D.survey(pc()); assert got["weights"] == "mix" and got["why"] == "Not enough space: 100 GB free. Free 34.9 GB more, or choose smaller weights.", got["why"]          # half of the experts fits
    free[root] = 200 * 10**9; _, got = D.survey(pc(), weights="ours"); assert "or choose smaller weights" in got["why"] and got["lack"] > 0
    _, got = D.survey(pc(), weights="ours_2bit"); assert got["lack"] and [f["name"] for f in got["files"]][:3] == ["magi2_experts_1bit.safetensors", "magi2_experts_2bit.safetensors", "magi2_trunk_int8.safetensors"]
    _, got = D.survey(pc("weights", "text", "vae"), lora=True); assert got["weights"] is None and [f["name"] for f in got["files"]] == ["ear_vae.pyt", REAL["lora"].name] and got["why"] == ""
    _, got = D.survey(pc("weights", "text", "vae", "sound")); assert not got["missing"] and not got["files"]
    plan, got = D.survey(pc("weights", "text", "vae", "sound"), weights="qtip"); assert len(plan) == 1 and got["missing"]                    # another one, on request
    free[str(home / "big")] = 500 * 10**9; plan, got = D.survey(pc(more=[str(home / "big")])); assert got["weights"] == "mix" and got["where"] == 0
    plan, got = D.survey(pc(more=[str(home / "big")]), weights="ours"); assert "1 to 4 bits" in got["why"] and got["where"] == 1 and plan[0][1] == str(home / "big") and plan[1][1] == f"{root}/text_encoders"
    _, got = D.survey(pc(more=[str(home / "big")]), where=1); assert got["weights"] == "mix" and got["where"] == 1
    os.makedirs(f"{root}/diffusion_models"); Path(root, "diffusion_models", REAL["mix"].name + ".part").touch()
    Path(root, "diffusion_models", REAL["mix"].name + ".part.json").write_text(json.dumps(dict(sha=REAL["mix"].sha, piece=1, pieces=[[10**11, 0]])))
    _, got = D.survey(pc()); assert got["weights"] == "mix" and got["why"] == "100 GB are there already." and got["need"] < 34 * 10**9
    _, got = D.survey(pc(), weights="qtip"); assert got["left"] == [dict(name=REAL["mix"].name + ".part", folder=f"{root}/diffusion_models", size=10**11)]
    begun = lambda key, gb_: Path(root, "diffusion_models", REAL[key].name + ".part.json").write_text(json.dumps(dict(sha=REAL[key].sha, piece=1, pieces=[[gb_ * 10**9, 0]]))) and Path(root, "diffusion_models", REAL[key].name + ".part").touch()
    for name in (".part", ".part.json"): os.rename(f"{root}/diffusion_models/{REAL['mix'].name}{name}", f"{root}/{name}")
    begun("mix_50", 3); _, got = D.survey(pc()); assert got["weights"] == "mix_50" and got["why"].endswith("are there already."), (got["weights"], got["why"])                     # after ComfyUI started again: not the 75% that need it too
    two = {"diffusion_models": [f"{root}/first", f"{root}/diffusion_models"]}; assert [(f.name, at) for f, at, _ in D._place(["mix_50", "mix_75"], two, set(), 0)] == [(REAL[k].name, f"{root}/diffusion_models") for k in ("mix_50", "mix_75")]        # the parts of one model lie together, also where the first is unfinished
    for name in (".part", ".part.json"): os.unlink(f"{root}/diffusion_models/{REAL['mix_50'].name}{name}"); os.rename(f"{root}/{name}", f"{root}/diffusion_models/{REAL['mix'].name}{name}")
    offered = lambda: {c["key"]: c["size"] for c in D.survey(pc("weights"))[1]["choices"] if c["key"] in D.ADDED}
    assert not offered()
    for key, extra in (("old_50", {"mix_old": 50885451776}), ("mix_50", {"mix_old": 50885451776, "mix_100": 50885451776}), ("old_75", {"mix_old": 25442725888, "mix_100": 50885451776}), ("old_100", {"mix_100": 50885451776})):       # who has a part can add the others, of its own kind
        with open(f"{root}/diffusion_models/{REAL[key].name}", "wb") as part_: part_.truncate(REAL[key].size)
        assert offered() == extra, (key, offered())
    for key in ("old_50", "mix_50", "old_75", "old_100"): os.unlink(f"{root}/diffusion_models/{REAL[key].name}")
    for wrong in (dict(weights="../x"), dict(weights="https://example.com/x"), dict(where=7), dict(where=-1), dict(where="/etc")): fails(lambda: D.survey(pc(), **wrong), "not on the list")
    print("4 bits on a fast SSD, otherwise the smallest weights; others on request; only keys of the list")

    # ---- another drive, when this one is full
    X = importlib.import_module("magi2_pack.engine.drives"); full, other = home / "full", home / "other"; lists = {"diffusion_models": [str(full / "diffusion_models")]}
    paths = sys.modules["folder_paths"] = types.ModuleType("folder_paths"); paths.get_user_directory = lambda: str(home / "user"); paths.get_folder_paths = lambda kind: lists[kind]
    paths.add_model_folder_path = lambda kind, path: lists.setdefault(kind, []).append(path) if path not in lists.get(kind, []) else None
    full.mkdir(); other.mkdir(); new = str(other / X.NAME)
    X._roots = lambda: [str(full), str(other)]
    X.os = types.SimpleNamespace(**{**vars(os), "stat": lambda p: types.SimpleNamespace(st_dev=2 if str(p).startswith(str(other)) else 1)}); X.shutil = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=9 * 10**11))
    assert X.offers(10**11) == [dict(path=new, free=9 * 10**11)] and X.offers(10**12) == []                                     # not the drive that ComfyUI uses already
    for wrong in ("/etc", str(other), None, ["x"]):
        try: X.use(wrong)
        except ValueError: pass
        else: raise AssertionError(wrong)
    assert os.listdir(other) == []; X.use(new)
    assert sorted(os.listdir(new)) == sorted(X.KINDS) and all(os.path.join(new, kind) in lists[kind] for kind in X.KINDS) and X.offers(1) == []
    before = {k: list(v) for k, v in lists.items()}; X.restore(); assert lists == before; lists = {"diffusion_models": [str(full / "diffusion_models")]}; X.restore(); assert lists["vae"] == [os.path.join(new, "vae")]        # after a restart
    small = str(home / "small"); free.clear(); free[small] = 5 * 10**9; free[new] = 5 * 10**11
    both = dict(have=set(), broken=set(), folders={kind: [f"{small}/{kind}", os.path.join(new, kind)] for kind in kinds})
    plan, got = D.survey(both); assert got["lack"] == 0 and got["weights"] == "mix" and all(folder.startswith(new) for _, folder, _ in plan), got            # all files beside the weights
    free[small] = 50 * 10**9; plan, got = D.survey(both); assert plan[0][1].startswith(new) and plan[1][1] == f"{small}/text_encoders"                      # each in its usual place, if there is room
    free.clear(); free[root] = 200 * 10**9; del sys.modules["folder_paths"]
    print("another drive: offered, made, remembered, and all files go there if the first is full")

    # ---- the page's requests
    for key, f in REAL.items(): D.FILES[key] = f._replace(size=len(data[f.path]), sha=hashlib.sha256(data[f.path]).hexdigest())
    shutil.rmtree(root); free[root] = 10**12; state = pc()
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def page():
        routes = web.RouteTableDef(); D.routes(types.SimpleNamespace(routes=routes), lambda: state); app = web.Application(); app.add_routes(routes)
        async with TestClient(TestServer(app)) as c:
            async def ask(path, /, **body):
                r = await c.post("/magi2_home/" + path, json=body); return r.status, await r.json()
            async def job(): return (await (await c.get("/magi2_home/download")).json())["job"]
            assert await job() is None
            was, D.drives.use = D.drives.use, lambda path: used.append(path); used = []
            for far in ({"Origin": "https://evil.example"}, {"X-Forwarded-For": "1.2.3.4"}, {"Host": "x.trycloudflare.com"}):
                assert (await c.post("/magi2_home/drive", json=dict(path="/x"), headers=far)).status == 400 and not used, far
            assert (await c.post("/magi2_home/drive", json=dict(path="/x"))).status == 200 and used == ["/x"]; D.drives.use = was
            for bad in (dict(weights="../../x"), dict(weights="http://example.com/a"), dict(weights=["ours"]), dict(where="/tmp"), dict(where=True)):
                status, a = await ask("download", **bad); assert status == 400 and "not on the list" in a["error"], a
            assert (await c.post("/magi2_home/download", data="x")).status == 400 and await job() is None and not os.path.exists(root)
            reset(slow=.03); status, a = await ask("download", weights="qtip"); assert status == 200 and a["job"]["state"] == "running", a
            first = D._job; assert (await ask("download", weights="ours"))[0] == 200 and D._job is first                 # it runs already
            for _ in range(1000):
                if (await job())["done"] > 200_000: break
                await asyncio.sleep(.01)
            await c.post("/magi2_home/download/stop"); first.thread.join(5); s = await job(); assert s["state"] == "stopped" and 200_000 < s["done"] < s["total"], s
            _, a = await ask("files"); assert "are there already" in a["why"] and a["weights"] == "qtip" and a["total"] - a["need"] >= 200_000                        # also after a restart
            reset(); await ask("download"); D._job.thread.join(20); s = await job(); assert s["state"] == "done" and s["done"] == s["total"] == a["total"], s
    asyncio.run(page())
    for key in ("qtip", "text", "vae", "sound"): f = D.FILES[key]; assert Path(root, f.kind, f.name).read_bytes() == data[f.path]
    print("the page starts, stops and goes on")

    # ---- files of single nodes: only there, beside another download, in the right folders
    kinds_x, X = ("diffusion_models", "loras", "latent_upscale_models", "text_encoders"), {key: f for files, _ in D.EXTRAS.values() for key, f in files.items()}
    assert not set(X) & set(REAL) and all(len(f.sha) == 64 and len(f.source[1]) == 40 for f in X.values())
    xroot = str(home / "extras"); free[xroot] = 10**12; two = [f"{xroot}/a", f"{xroot}/b"]
    state_x = dict(one=["refiner_int8", "refiner_bf16"], others=["refiner_lora"], cut={}, folders={kind: [f"{r}/{kind}" for r in two] for kind in kinds_x}); seen = []
    D.finders.update(refiner=lambda values: seen.append(values) or state_x, upscaler=lambda values: dict(state_x, one=[], others=["upscaler_v4"]))
    plan, got = D.survey_extra("refiner"); assert got["need"] == 7010257912 + 1175556185 and got["weights"] == "refiner_int8" and [c["key"] for c in got["choices"]] == ["refiner_int8", "refiner_bf16"]
    assert [os.path.join(folder, f.name) for f, folder, _ in plan] == [f"{xroot}/a/diffusion_models/magi2_refiner/magi2_refiner_int8_convrot.safetensors", f"{xroot}/a/loras/refiner_w1t7_1step_r128/adapters.pt"]
    assert D.survey_extra("refiner", weights="refiner_bf16")[1]["need"] == 13484643144 + 1175556185 and D.gb(102338840) == "102 MB"
    plan, got = D.survey_extra("upscaler"); assert [(f.name, folder) for f, folder, _ in plan] == [("wan2.2_latent_upscaler_v4_mamad8.safetensors", f"{xroot}/a/latent_upscale_models")] and got["choices"] == []
    free[xroot] = 3 * 10**9; assert "Not enough space" in D.survey_extra("refiner")[1]["why"] and not D.survey_extra("upscaler")[1]["lack"]; fails(lambda: D.start_extra("refiner"), "Not enough space")
    free.clear(); free.update({f"{xroot}/a": 10**9, f"{xroot}/b": 10**11, xroot: 10**11, root: 10**12}); assert all(folder.startswith(f"{xroot}/b") for _, folder, _ in D.survey_extra("refiner")[0])          # the first with room
    free.clear(); free.update({xroot: 10**12, root: 10**12})
    assert D.survey_extra("refiner", weights=None)[0][0][1] and D.survey_extra("refiner")[1]["missing"]; cut = f"{xroot}/mine"; state_x["cut"] = {"refiner_int8": cut}; assert D.survey_extra("refiner")[0][0][1] == cut; state_x["cut"] = {}
    for wrong in (("x",), ("",), ("refiner", (), "ours"), ("upscaler", (), "refiner_int8")): fails(lambda: D.survey_extra(*wrong), "not on the list")
    for there in ((), ("weights", "text", "vae", "sound")): assert not {f["name"] for f in D.survey(pc(*there), lora=True)[1]["files"]} & {f.name for f in X.values()}                        # nobody else is offered them
    for i, (key, f) in enumerate(X.items()):
        data[f.path] = random.Random(100 + i).randbytes(400_000)
        next(files for files, _ in D.EXTRAS.values() if key in files)[key] = f._replace(size=400_000, sha=hashlib.sha256(data[f.path]).hexdigest())

    async def extras():
        routes = web.RouteTableDef(); D.routes(types.SimpleNamespace(routes=routes), lambda: state); app = web.Application(); app.add_routes(routes)
        async with TestClient(TestServer(app)) as c:
            async def ask(path, /, **body):
                r = await c.post("/magi2_home/" + path, json=body); return r.status, await r.json()
            async def job(name): return (await (await c.get("/magi2_home/download?for=" + name)).json())["job"]
            for path, body in (("files?for=x", {}), ("files?for=refiner", dict(values="auto")), ("files?for=refiner", dict(values=[1])), ("download?for=refiner", dict(weights="../x")), ("download?for=refiner", dict(weights=[1]))):
                status, a = await ask(path, **body); assert status == 400 and "not on the list" in a["error"], (path, body, a)
            assert await job("refiner") is None and await job("x") is None and not os.path.exists(xroot)
            shutil.rmtree(root); reset(slow=.03); await ask("download", weights="qtip"); status, a = await ask("download?for=refiner", values=["auto"]); assert status == 200 and seen[-1] == ["auto"] and a["job"]["state"] == "running"
            assert D._job.thread.is_alive() and D._extra_jobs["refiner"].thread.is_alive() and D._coming("refiner") and all(x[0].name not in {f.name for f in X.values()} for x in D._coming("refiner"))      # both at once
            for _ in range(1000):
                if (await job("refiner"))["done"] > 100_000: break
                await asyncio.sleep(.01)
            await c.post("/magi2_home/download/stop?for=refiner"); D._extra_jobs["refiner"].thread.join(5); s = await job("refiner"); assert s["state"] == "stopped" and s["files"] == [X["refiner_int8"].name, "adapters.pt"] and s["total"] == 800_000 and D._job.thread.is_alive()
            _, a = await ask("files?for=refiner"); assert "are there already" in a["why"] and a["need"] < 700_001, a
            reset(); await ask("download?for=refiner", values=["auto"]); D._extra_jobs["refiner"].thread.join(20); assert (await job("refiner"))["state"] == "done"; D._job.thread.join(20)
    asyncio.run(extras())
    for key in ("refiner_int8", "refiner_lora"): f = D.REFINER[key]; assert Path(xroot, "a", f.kind, f.sub, f.name).read_bytes() == data[f.path]
    assert sum(len(files) for *_, files in os.walk(xroot)) == 2
    print("the files of 'Refiner' and 'Small Steps': only there, beside another download, stop and go on, right folders")

    # ---- the workflows
    links = {f.name: (D.link(f, D.HUB), f.kind) for f in (*REAL.values(), *D.UPSCALER.values(), *D.LORAS.values())}
    for path in sorted((ROOT / "workflows").glob("*.json")):
        flow = json.loads(path.read_text("utf-8"))
        for x in [*flow["nodes"], *(x for g in flow.get("definitions", {}).get("subgraphs", ()) for x in g["nodes"])]:
            named = [v for v in (x.get("widgets_values") or ()) if isinstance(v, str) and v in links]
            models = {m["name"]: (m["url"], m["directory"]) for m in x.get("properties", {}).get("models", ())}
            if "last_pass_h3" in path.name:                          # the files of MiniMax H3, which 'Load Model' doesn't know: ComfyUI offers them
                assert all(url.startswith("https://huggingface.co/Comfy-Org/") for url, _ in models.values()) and not named, f"{path.name}, {x['type']}"
                continue
            if "with_magi2_comfyui" not in path.name:                # ComfyUI would offer to download these before it opens the example, without MAGI-2 itself: 'Load Model' fetches all
                assert not models, f"{path.name}, {x['type']}: no list of files"
                if x["type"] == "MAGI2HomeSmallSteps":
                    assert x["widgets_values"][2:4] == [D.NEWEST, 0.], f"{path.name}: one upscaler for every enlargement"
                continue
            assert models == {v: links[v] for v in named}, f"{path.name}, {x['type']}: its links aren't those of engine/download.py"
    page = (ROOT / "web/download.js").read_text("utf-8")
    assert f'LORA = "{REAL["lora"].name}"' in page and f'NEWEST = "{D.NEWEST}", CRISP = "{D.CRISP}"' in page and f"LoRA for {REAL['lora'].does.replace(' steps', '', 1)}" in page
    assert all(f'"{name}"' in page for name in D.EXTRAS)
    bare = lambda text: re.sub(r"\{\d+\}|\d+(?:\.\d+)*", "#", text)
    said = {bare(t) for t in json.loads((ROOT / "web/words/fr.json").read_text("utf-8"))}
    unsaid = {f.does for f in (*REAL.values(), *D.REFINER.values(), *D.UPSCALER.values(), *D.WRITER.values(), *D.LORAS.values()) if f.does != "MAGI-2" and bare(f.does) not in said}
    assert not unsaid, f"no translation, see HEARD in locales/words.py: {unsaid}"
    print("the example workflows leave the files to 'Load Model'")
finally:
    server.shutdown(); shutil.rmtree(home, ignore_errors=True)
print("all right")
