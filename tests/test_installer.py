"""installer.py: finds ComfyUI (portable, Desktop, own folder), its Python, installs with git or as a ZIP, updates, keeps what the user changed, goes on after a stop. python tests/test_installer.py"""
import contextlib, http.client, http.server, importlib.util, io, json, os, shutil, subprocess, sys, tempfile, threading, types, zipfile
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("installer", ROOT / "installer.py")
I = importlib.util.module_from_spec(spec); spec.loader.exec_module(I)
I.time = types.SimpleNamespace(sleep=lambda s: None, strftime=__import__("time").strftime)
running, I.running = I.running, lambda: []                                                                           # not the ComfyUI that runs on this PC
home = Path(tempfile.mkdtemp(prefix="Jürgen & Zoë (1) ")).resolve()


def comfy(folder):
    folder.mkdir(parents=True)
    for f in ("main.py", "folder_paths.py"): (folder / f).touch()
    return folder


def python(folder):
    p = folder / ("python.exe" if I.WINDOWS else "bin/python"); p.parent.mkdir(parents=True); p.touch(); return p


def fails(f, *words):
    try: f()
    except I.Problem as e: assert all(w in str(e) for w in words), e
    else: raise AssertionError("no error")


def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, text in files.items(): z.writestr(f"{I.NAME}-main/{name}", text)
    return b.getvalue()


# ---- finding
portable = comfy(home / "AI" / "ComfyUI_windows_portable" / "ComfyUI"); embedded = python(portable.parent / "python_embeded")
own = comfy(home / "ComfyUI"); venv = python(own / ".venv")
with patch.object(I, "desktop", return_value=None):
    found = I.search([], [home, home / "AI"])
    assert {c.base for c in found} == {portable, own}, found
    assert len(I.search([portable / "custom_nodes" / I.NAME, portable], [home / "AI"])) == 1                         # found twice, listed once
    assert I.named(f'"{portable.parent}"').home == portable and I.named(own).home == own                             # dragged into the window: with quotes
    fails(lambda: I.named(home / "nothing"), "no ComfyUI")
    with patch.dict(os.environ): 
        for k in ("VIRTUAL_ENV", "CONDA_PREFIX"): os.environ.pop(k, None)
        assert I.Comfy(portable).pythons()[0] == embedded and I.Comfy(own).pythons()[0] == venv
fails(lambda: I.choose([], True), "--comfyui"); fails(lambda: I.choose(found, True), str(own), str(portable))
with patch("builtins.input", side_effect=["x", "9", "2"]), contextlib.redirect_stdout(io.StringIO()): assert I.choose(found, False) is found[1]
with patch("builtins.input", side_effect=EOFError), contextlib.redirect_stdout(io.StringIO()): fails(lambda: I.choose(found, False), "Nobody")

# one that runs, as in a container: found by its process, with the Python and the folders it was started with
far, data, proc = comfy(home / "somewhere" / "x"), home / "data", home / "proc"; its = python(home / "env7")
for pid, words in ((12, [str(its), "main.py", "--listen", "--base-directory", str(data)]), (13, [str(its), "other.py"]), (14, [str(its), "main.py"])):
    p = proc / str(pid); p.mkdir(parents=True); (p / "cmdline").write_bytes("\0".join([*words, ""]).encode()); (p / "environ").write_bytes(b"A=1\0"); (p / "cwd").symlink_to(far if pid < 14 else home)
r, = running(proc); assert (r.home, r.base, r.python, r.arguments) == (far, data, str(its), ["--base-directory", str(data)]) and r.pythons()[0] == its
with patch.object(I, "running", return_value=[r]), patch.object(I, "desktop", return_value=None): assert [c.base for c in I.search([far], [])] == [data]
with patch.object(Path, "home", return_value=home): (home / "miniforge3/envs/ComfyUI").mkdir(parents=True); (home / "miniforge3/envs/other").mkdir(); assert [p.name for p in I.conda()] == ["ComfyUI"]
shutil.rmtree(home / "miniforge3")

# ComfyUI Desktop: nodes and models in the user's folder, the program in the app
base, app = home / "Dokumente" / "Comfy Üser", comfy(home / "Programs" / "@comfyorgcomfyui-electron" / "resources" / "ComfyUI"); python(base / ".venv")
config = home / "config" / "ComfyUI"; config.mkdir(parents=True); (config / "config.json").write_text(json.dumps({"basePath": str(base)}, ensure_ascii=False), "utf-8"); (config / "extra_models_config.yaml").touch()
with patch.dict(os.environ, APPDATA=str(config.parent), XDG_CONFIG_HOME=str(config.parent), LOCALAPPDATA=str(home)):
    d = I.desktop(); assert (d.home, d.base, d.nodes) == (app, base, base / "custom_nodes")
    assert d.arguments == ["--base-directory", str(base), "--extra-model-paths-config", str(config / "extra_models_config.yaml")] and d.pythons()[0].is_relative_to(base / ".venv")
    assert I.named(base).base == base and I.named(app).base == base
    assert [c.base for c in I.search([], [app.parent])] == [base]                                                     # never into the program's own folder
    (config / "config.json").write_text("{"); assert I.desktop() is None

# ---- its Python
with patch.object(I, "probe", side_effect=lambda p: {"torch": "2.9"} if p == venv else {"torch": None}): assert I.python_of(I.Comfy(own))[0] == venv
with patch.object(I, "probe", return_value=None): fails(lambda: I.python_of(I.Comfy(own)), "--python"); fails(lambda: I.python_of(I.Comfy(own), "x"), "x has no")
assert I.probe(sys.executable)["python"] == sys.version.split()[0] and I.probe(home / "nothing") is None
assert "driver" in I.advice(dict(card=None, cuda="12.8")) and "12.8" in I.advice(dict(card="x", cuda="12.6")) and not I.advice(dict(card="x", cuda="13.0")) and "PyTorch for" in I.advice(dict(card=None, cuda=None))

# ---- the nodes as a ZIP, from a small server on this PC
answers = []


class Hub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        code, data, size = answers.pop(0) if len(answers) > 1 else answers[0]
        self.send_response(code); self.send_header("Content-Length", str(size or len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/x.zip"; one = zipped({"nodes.py": "1", "engine/a.py": "1", "gone.py": "1"}); two = zipped({"nodes.py": "2", "engine/a.py": "2", "new.py": "2"})
nodes = own / "custom_nodes"; nodes.mkdir(); target = nodes / I.NAME
assert I.how(nodes, True)[0] == "clone" and I.how(nodes, False)[0] == "unpack"
answers[:] = [(500, b"", 0), (200, one[:50], len(one)), (200, one, 0)]                                                # an error, then cut off, then right
assert I.unpack(target, url) is None and (target / "gone.py").exists()
(target / "mine.json").write_text("mine"); (target / "engine/__pycache__").mkdir(); (target / "engine/__pycache__/a.pyc").touch()
I.beside(target, "new").mkdir(); (I.beside(target, "new") / "half").touch()                                          # an earlier start was interrupted
answers[:] = [(200, two, 0)]
assert I.how(nodes, True)[:2] == ("unpack", target) and I.unpack(target, url) is None
assert (target / "nodes.py").read_text() == "2" and (target / "new.py").exists() and not (target / "gone.py").exists() and (target / "mine.json").read_text() == "mine"
assert [p.name for p in nodes.iterdir()] == [I.NAME]
(target / "engine/a.py").write_text("changed by the user")
kept = I.unpack(target, url); assert kept.name.endswith(".disabled") and (kept / "engine/a.py").read_text() == "changed by the user" and (target / "engine/a.py").read_text() == "2"
(target / "engine/a.py").write_text("again"); again = I.unpack(target, url); assert again != kept and kept.exists() and (again / "engine/a.py").read_text() == "again"        # the first one stays too
fails(lambda: I.unpack(target, "http://127.0.0.1:9/x"), "GitHub"); assert (target / "nodes.py").read_text() == "2"
answers[:] = [(200, zipped({"../../evil.py": "x"}), 0)]; fails(lambda: I.unpack(target, url), "Unexpected"); assert not (own / "evil.py").exists()
answers[:] = [(200, b"<html>Please sign in</html>", 0)]; fails(lambda: I.unpack(target, url), "network"); assert (target / "nodes.py").read_text() == "2"
with patch.object(I.shutil, "copyfileobj", side_effect=http.client.IncompleteRead(b"x")): fails(lambda: I.unpack(target, url), "GitHub does not answer")        # sent without a length, and cut off
answers[:] = [(200, zipped({"readme": "x"}), 0)]; fails(lambda: I.unpack(target, url), "does not hold"); assert (target / "nodes.py").read_text() == "2"

# Windows: something holds the folder for a moment, or ComfyUI runs
answers[:], real, count = [(200, two, 0)], os.rename, [0]


def held(times):
    def rename(a, b):
        count[0] += 1
        if count[0] <= times: raise PermissionError(13, "in use")
        return real(a, b)
    count[0] = 0
    return patch.object(I.os, "rename", rename)


with held(3): I.unpack(target, url)
with held(99): fails(lambda: I.unpack(target, url), "Close ComfyUI")
assert (target / "nodes.py").read_text() == "2"
with patch.object(I, "in_use", return_value=True): fails(lambda: I.install("unpack", target), "running")
for name, word in ((".tracking", "Manager"),):
    (target / name).touch(); assert I.how(nodes, True)[0] == "keep" and word in I.how(nodes, True)[2]; (target / name).unlink()
shutil.rmtree(target); target.mkdir(); fails(lambda: I.how(nodes, True), "Rename it"); target.rmdir()

# ---- with git
if shutil.which("git"):
    source = home / "source"; source.mkdir()
    def commit(text):
        (source / "nodes.py").write_text(text); g("add", "."); g("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", text)
    def g(*a): subprocess.run(["git", "-C", str(source), *a], check=True, stdout=subprocess.DEVNULL)
    g("init", "-qb", "main"); commit("1")
    with patch.object(I, "REPO", source.as_uri()), contextlib.redirect_stdout(io.StringIO()):
        I.beside(target, "new").mkdir(exist_ok=True); I.install(*I.how(nodes, True)[:2]); assert (target / "nodes.py").read_text() == "1"
        commit("2"); assert I.how(nodes, True)[0] == "pull"; I.install("pull", target); assert (target / "nodes.py").read_text() == "2"
        assert I.how(nodes, False)[0] == "keep"
        (target / "nodes.py").write_text("mine"); assert I.how(nodes, True)[0] == "keep" and "changed" in I.how(nodes, True)[2]
        subprocess.run(["git", "-C", str(target), "checkout", "-q", "."]); subprocess.run(["git", "-C", str(target), "checkout", "-qb", "mine"]); assert "branch" in I.how(nodes, True)[2]

# ---- all of it: a dry run changes nothing, a question can be answered with no, a run hands on to download.py
shutil.rmtree(target, ignore_errors=True); had = dict(python="3.12", torch="2.9", cuda="12.8", card="RTX 4060", gb=8, missing=["av"]); calls = []; no_pip = False
def program(c, **k):
    if c[-1] != "--version": calls.append([str(x) for x in c])
    return types.SimpleNamespace(returncode=int(c[-1] == "--version" and no_pip))
def run(*a):
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(I, "probe", return_value=had), patch.object(I, "desktop", return_value=None), patch.object(I, "ZIP", url), patch.object(I.shutil, "which", return_value=None), \
            patch.object(I.subprocess, "run", program):
        code = I.run(*I.options(["--comfyui", str(own), *a]))
    return code, out.getvalue()
before = sorted(home.rglob("*")); code, said = run("--dry-run"); assert code == 0 and not calls and "Nothing was changed" in said and "RTX 4060, 8 GB" in said and "Install av" in said and sorted(home.rglob("*")) == before
with patch("builtins.input", return_value="n"): assert run()[0] == 0 and not calls and not target.exists()
answers[:] = [(200, two, 0)]; code, said = run("--yes", "--weights", "qtip"); assert code == 0 and target.exists() and len(calls) == 2, said
assert calls[0][1:] == ["-s", "-m", "pip", "install", "av"] and calls[1][-3:] == ["--weights", "qtip", "--yes"] and calls[1][2] == str(target / "download.py")

no_pip = True                                                                                                         # an environment by uv has no pip
with patch.object(I.subprocess, "run", program):
    with patch.object(I.shutil, "which", return_value="uv"): calls.clear(); I.add("py", ["av"]); assert calls == [["uv", "pip", "install", "--python", "py", "av"]]
    with patch.object(I.shutil, "which", return_value=None): calls.clear(); I.add("py", ["av"]); assert [c[3] for c in calls] == ["ensurepip", "pip"]
no_pip = False

# ---- a rented machine: ComfyUI too
fresh = home / "fresh"; fresh.mkdir(); there = fresh / "ComfyUI"
whole = zipped({"main.py": "", "folder_paths.py": "", "requirements.txt": "torch"}); answers[:] = [(200, whole, 0)]
with patch.object(I, "fetch", lambda u, f: f.write(whole)), patch.object(I.shutil, "which", lambda n: "uv" if n == "uv" else None), patch.object(I, "probe", return_value={**had, "chip": [8, 9]}), patch.object(I.subprocess, "run", program), \
        contextlib.redirect_stdout(io.StringIO()):
    calls.clear(); assert I.new_comfy(there) == there / ".venv/bin/python" and [c[1] for c in calls] == ["venv", "pip"] and I.is_comfy(there)
    calls.clear(); assert I.new_comfy(there, here=True) == Path(sys.executable) and calls[0][1:4] == ["-m", "pip", "install"]            # its PyTorch fits
    with patch.object(I, "probe", return_value={**had, "cuda": "12.6"}): calls.clear(); assert I.new_comfy(there, here=True) == there / ".venv/bin/python"
(fresh / "other").mkdir(); (fresh / "other/x").touch(); fails(lambda: I.new_comfy(fresh / "other"), "Rename it")
place = Path.cwd()
def new(*a, folder=fresh, **m):
    os.chdir(folder)
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out, patch.object(I, "machine", return_value={**dict(card="RTX 4090", gb=24, driver="590.1", ram=60, free=400), **m}), patch.object(I, "probe", return_value=had), \
                patch.object(I, "new_comfy", side_effect=lambda h, here: calls.append(("new", h, here)) or (h.mkdir(exist_ok=True), (h / "main.py").touch(), (h / "folder_paths.py").touch(), Path(sys.executable))[-1]), \
                patch.object(I, "install", lambda *a: None), patch.object(I, "start", side_effect=lambda *a: calls.append(("start", *a[2:])) or 0), patch.object(I, "search", side_effect=AssertionError("--new looks only here")), patch.object(I.subprocess, "run", program):
            calls.clear(); return I.run(*I.options(a)), out.getvalue()
    finally: os.chdir(place)
inside = own / "rented"; inside.mkdir()                                                                                # below another ComfyUI, which stays alone
code, said = new("--new", "--dry-run", folder=inside); assert code == 0 and not calls and "Install ComfyUI with PyTorch" in said and "Note" not in said
code, said = new("--new", "--dry-run", folder=inside, card="Tesla T4", driver="550.1", free=100); assert "take another machine" in said and "do not load on Tesla T4" in said and "143 GB" in said
code, said = new("--new", "--yes", "--start=--cpu --lowvram", "--listen", "--port", "9000", "--lora", folder=inside); assert code == 0 and calls[0] == ("new", inside / "ComfyUI", False) and calls[-1] == ("start", 9000, True, ["--cpu", "--lowvram"]), calls
assert calls[-2][-2:] == ["--lora", "--yes"]                                                                          # the weights before the start
code, said = new("--new", "--yes", "--no-weights", folder=inside); assert not any(c[0] in ("new", "start") for c in calls)      # again: it goes on with what is there
for card, right in (("NVIDIA L4", 1), ("NVIDIA GeForce RTX 5090", 1), ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 1), ("NVIDIA A40", 1), ("NVIDIA A100-SXM4-40GB", 1), ("Tesla T4", 0), ("NVIDIA H100 PCIe", 0)): assert bool(I.wrong_card(card, I.chip_of(card))) != bool(right), card
assert "580" in I.old_driver("575.57") and not I.old_driver("580.65.06") and not I.old_driver(None) and "do not load" in I.advice(dict(card="H100", cuda="12.8", chip=[9, 0])) and not I.advice(dict(card="A100", cuda="12.8", chip=[8, 0])) and not I.advice(dict(card="L4", cuda="12.8", chip=[8, 9]))
with patch.dict(os.environ, RUNPOD_POD_ID="abc"): assert "https://abc-8188.proxy.runpod.net" in I.address(8188, True) and "ssh -L 8188" in I.address(8188, False)
with patch.dict(os.environ, VAST_TCP_PORT_8188="4711", PUBLIC_IPADDR="host.example"): os.environ.pop("RUNPOD_POD_ID", None); assert I.address(8188, True) == "http://host.example:4711"

# a ComfyUI that starts, one that is there already, one that breaks off
real = importlib.util.module_from_spec(spec); spec.loader.exec_module(real); real.Problem = I.Problem; toy = home / "toy"; toy.mkdir()
free = __import__("socket").socket(); free.bind(("127.0.0.1", 0)); port = free.getsockname()[1]; free.close()
(toy / "main.py").write_text("import http.server, sys\nif '--break' in sys.argv: sys.exit('no such option')\nclass H(http.server.BaseHTTPRequestHandler):\n def do_GET(s): s.send_response(200); s.end_headers()\nhttp.server.HTTPServer(('127.0.0.1', int(sys.argv[2])), H).serve_forever()")
with contextlib.redirect_stdout(io.StringIO()) as out:
    fails(lambda: real.start(real.Comfy(toy), sys.executable, port, False, ["--break"]), "did not start", "no such option")
    assert real.start(real.Comfy(toy), sys.executable, port, False, []) == 0; pid = int(out.getvalue().rsplit("kill ", 1)[1].split()[0])
    try: assert real.start(real.Comfy(toy), sys.executable, port, False, []) == 0 and "runs already" in out.getvalue()
    finally: os.kill(pid, 15)

# the sizes that --check names are those of engine/download.py
pack = types.ModuleType("magi2_pack"); pack.__path__ = [str(ROOT)]; sys.modules["magi2_pack"] = pack; D = __import__("importlib").import_module("magi2_pack.engine.download")
assert I.WHOLE == {key: round(sum(D.FILES[f].size for f in (*D.WEIGHTS[key][0], *D.ALWAYS, "lora", D.PREVIEW)) / 1e9) for key in I.WHOLE} and ["w4a8", next(iter(I.WHOLE))] == [key for key, w in D.WEIGHTS.items() if w[2]] and I.FAST == D.FAST, I.WHOLE

# --check names the 4 bits where the drive is fast and large enough
def said(free, speed):
    old = I.machine, I.drive_speed
    I.machine, I.drive_speed = lambda folder: dict(card="NVIDIA GeForce RTX 5090", gb=32, driver="580.1", ram=64, free=free), lambda folder: speed
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out: I.check("/")
        return out.getvalue()
    finally: I.machine, I.drive_speed = old
assert "--weights w4a8" in said(400, 7.1) and "w4a8 295 GB" in said(400, 3.) and not any("--weights w4a8" in said(*x) for x in ((300, 7.1), (400, 6.), (400, None)))

# ---- the notebook for Colab: three cells, right Python, options that the installer knows
book = json.loads((ROOT / "notebooks/magi2_colab.ipynb").read_text("utf-8")); cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
assert len(cells) == 3 and all(c.startswith("#@title") for c in cells) and not any(c.get("outputs") for c in book["cells"])
known = {o for a in __import__("re").findall(r'add_argument\("(--[a-z0-9-]+)"', (ROOT / "installer.py").read_text("utf-8") + (ROOT / "download.py").read_text("utf-8")) for o in [a]}
for c in cells:
    compile("\n".join(line[:len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith("!") else line for line in c.splitlines()), "cell", "exec")
    for line in c.splitlines():
        if "installer.py" in line and line.startswith("!"): assert set(__import__("re").findall(r"(?<!\S)\"?(--[a-z0-9-]+)", line)) <= known, line
assert "install.py" not in {p.name for p in ROOT.iterdir()}                                                           # ComfyUI Manager would start it by itself
for bat in ROOT.glob("*.bat"):
    text = bat.read_bytes().decode("ascii"); assert text.count("\n") == text.count("\r\n"), f"{bat.name}: Windows needs CRLF"
    assert not __import__("re").search(r'\\" %\*', text), f"{bat.name}: a backslash before the quote takes the quote with it"
assert '--comfyui "%AT%\\." %*' in (ROOT / "install_windows.bat").read_text("ascii")                                 # D:\ too
box = home / "portable"
for name in ("main.py", "folder_paths.py"): (box / "ComfyUI").mkdir(parents=True, exist_ok=True); (box / "ComfyUI" / name).write_text("")
(box / "python_embeded").mkdir()
for said in (box, f"{box}/.", box / "ComfyUI", f"{box}/ComfyUI/.", box / "python_embeded", f"{box}/python_embeded/."): assert I.named(said).home == (box / "ComfyUI").absolute(), said
(box / "models").mkdir()
try: I.named(box / "models")
except I.Problem: pass
else: raise AssertionError("only the Python's folder stands for the ComfyUI beside it")
shutil.rmtree(home)
print("installer: ok")
