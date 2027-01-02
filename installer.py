"""Installs or updates the MAGI-2 nodes in ComfyUI, then downloads the weights. Started again, it goes on where it stopped.

    python3 installer.py                       finds ComfyUI and asks before it changes anything
    python3 installer.py --dry-run             shows what it would do
    python3 installer.py --comfyui FOLDER      this ComfyUI
    python3 installer.py --check               looks at card, driver, RAM and drive, and says what fits. Installs nothing
    python3 installer.py --new --start         on a rented machine: installs ComfyUI too, and starts it

On Windows, double-click install_windows.bat. Any Python from 3.8 will do. Files come from GitHub, PyPI and Hugging Face only."""
import argparse
import hashlib
import http.client
import json
import os
import shlex
import shutil
import ssl
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

NAME, WINDOWS = "ComfyUI-MAGI2-Mamad", os.name == "nt"
REPO = "https://github.com/mamad8c/" + NAME
ZIP = REPO + "/archive/refs/heads/main.zip"
COMFY = "https://github.com/comfyanonymous/ComfyUI"
WHOLE = {"mix": 134, "qtip": 158, "w4a8": 295, "ours": 338}          # GB on the drive with all other files. The smallest first: engine/download.py proposes it, or w4a8 where the drive is fast and large enough
FAST = 6.5                                                           # GB/s, as there
PACKAGES = 9                                                         # GB of ComfyUI with PyTorch
NOTE = ".installed.json"                                             # what we unpacked: path -> SHA-256
NEEDS = {**{name: name for name in ("numpy", "safetensors", "einops", "scipy", "psutil", "aiohttp", "av")}, "PIL": "Pillow"}      # module -> package. PyTorch belongs to ComfyUI
PROBE = """import importlib.util as u, json, sys
r = dict(python=sys.version.split()[0], missing=[m for m in %r if not u.find_spec(m)], torch=None, cuda=None, card=None, gb=0, chip=None)
try:
    import torch
    r.update(torch=torch.__version__, cuda=torch.version.cuda)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        r.update(card=p.name, gb=round(p.total_memory / 2**30), chip=[p.major, p.minor])
except Exception as e:
    r["error"] = repr(e)
print("MAGI2" + json.dumps(r))""" % (list(NEEDS),)


class Problem(Exception):
    """Its text is for the user."""


# ---- finding ComfyUI

class Comfy:
    """home: its program (main.py, folder_paths.py). base: its custom_nodes and models, another folder in the Desktop app. arguments: what its start needs to find the models. python: the one that runs it now, if it runs."""
    def __init__(self, home, base=None, arguments=(), python=None):
        self.home, self.base, self.arguments, self.python = Path(home), Path(base or home), list(arguments), python

    nodes = property(lambda self: self.base / "custom_nodes")

    def pythons(self):
        """The Pythons that may run it, the likeliest first."""
        inside = ("python.exe", "Scripts/python.exe") if WINDOWS else ("bin/python",)
        places = [self.home.parent / "python_embeded", self.home.parent / "python_embedded"]
        places += [folder / name for folder in dict.fromkeys((self.base, self.home, self.home.parent)) for name in (".venv", "venv", "env")]
        places += [Path(os.environ[key]) for key in ("VIRTUAL_ENV", "CONDA_PREFIX") if os.environ.get(key)]
        places += conda()
        found = [*([Path(self.python)] if self.python else []), *(place / name for place in places for name in inside), Path(sys.executable)]
        found += [Path(p) for p in map(shutil.which, ("python3", "python")) if p and "WindowsApps" not in p]
        return [p for p in dict.fromkeys(found) if is_file(p)]


def conda():
    """conda's environments with ComfyUI in their name, also if none is active in this window"""
    roots = [Path.home() / name for name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge")] + ([] if WINDOWS else [Path("/opt/conda")])
    try:
        return [p for root in roots if (root / "envs").is_dir() for p in sorted((root / "envs").iterdir()) if "comfy" in p.name.lower()]
    except OSError:
        return []


def running(proc="/proc"):
    """Linux: every ComfyUI that runs, wherever it lies, with its Python and its folders. In a container it often lies where nobody would look."""
    found = []
    for p in sorted(Path(proc).glob("[0-9]*")):
        try:
            words = (p / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")[:-1]
            at = next((i for i, w in enumerate(words) if i and Path(w).name == "main.py"), None)
            if at is None:
                continue
            cwd = Path(os.readlink(p / "cwd"))
            home = (cwd / words[at]).parent
            if not is_comfy(home):
                continue
            own = dict(line.split("=", 1) for line in (p / "environ").read_bytes().decode("utf-8", "replace").split("\0") if "=" in line)
            python = str(cwd / words[0]) if "/" in words[0] else shutil.which(words[0], path=own.get("PATH", ""))        # not /proc/…/exe: that leads out of a venv
            given = {}
            for i, w in enumerate(words[at + 1:], at + 1):
                name, _, value = w.partition("=")
                if name in ("--base-directory", "--extra-model-paths-config") and (value or i + 1 < len(words)):
                    given[name] = str(cwd / (value or words[i + 1]))
            found.append(Comfy(home, given.get("--base-directory"), [x for pair in given.items() for x in pair], python))
        except (OSError, ValueError):                                # it ended, or belongs to somebody else
            continue
    return found


def is_file(path):
    try:
        return Path(path).is_file()
    except OSError:                                                  # a drive that is gone, a folder that is closed to us
        return False


def is_comfy(folder):
    return is_file(Path(folder, "folder_paths.py")) and is_file(Path(folder, "main.py"))


def desktop():
    """ComfyUI Desktop: its program lies beside the app, nodes and models in a folder that the user chose."""
    config = Path(os.environ.get("APPDATA") or "-") if WINDOWS else Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        base = Path(json.loads((config / "ComfyUI" / "config.json").read_text("utf-8-sig"))["basePath"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    apps = Path(os.environ.get("LOCALAPPDATA") or "-", "Programs")
    paths = config / "ComfyUI" / "extra_models_config.yaml"
    arguments = ["--base-directory", str(base), *(["--extra-model-paths-config", str(paths)] if is_file(paths) else [])]
    for home in (base / "ComfyUI", apps / "ComfyUI/resources/ComfyUI", apps / "@comfyorgcomfyui-electron/resources/ComfyUI", Path("/opt/ComfyUI/resources/ComfyUI")):
        if is_comfy(home):
            return Comfy(home, base, arguments)
    return None


def drives():
    """Windows: the fixed drives. Not the network, which can take a minute to answer."""
    import ctypes
    kernel = ctypes.windll.kernel32
    kernel.SetErrorMode(1)                                           # no window about an empty card reader
    return [Path(f"{letter}:\\") for i, letter in enumerate(string.ascii_uppercase) if kernel.GetLogicalDrives() >> i & 1 and kernel.GetDriveTypeW(f"{letter}:\\") == 3]


def places():
    home = Path.home()
    near = [p for start in (Path.cwd(), Path(__file__).absolute().parent) for p in (start, *start.parents)]
    wide = [home, *(home / name for name in ("Desktop", "Documents", "Downloads", "AI", "ai", "apps", "projects", "git"))]
    wide += [p for d in drives() for p in (d, d / "AI", d / "Apps", d / "Programs", d / "Tools")] if WINDOWS else map(Path, ("/opt", "/data", "/mnt", "/srv"))
    roots = [home, *(drives() if WINDOWS else [])]                    # Stability Matrix and Pinokio
    wide += [Path(os.environ.get("APPDATA") or home / ".config") / "StabilityMatrix" / "Packages", *(p for d in roots for p in (d / "StabilityMatrix" / "Data" / "Packages", d / "pinokio" / "api" / "comfy.git"))]
    return near, wide


def search(near, wide):
    """Every ComfyUI that runs, and those in these folders and up to two levels below."""
    found = running()

    def look(folder, depth):
        if is_comfy(folder):
            found.append(Comfy(folder))
        elif depth:
            try:
                inside = sorted(p for p in Path(folder).iterdir() if "comfy" in p.name.lower())
            except OSError:
                return
            for p in inside:
                look(p, depth - 1)
    for p in near:
        look(p, 0)
        look(p / "ComfyUI", 0)
    app = desktop()
    if app:
        found.append(app)
    for p in wide:
        look(p, 2)
        look(p / "app", 0)
    once = {}
    for c in found:
        if c.python or c is app or not any(same(c.home, o.home) for o in found if o is app or o.python and not same(o.base, o.home)):       # a program whose nodes lie elsewhere, as in the Desktop app, is no place for them
            once.setdefault(os.path.normcase(os.path.realpath(c.base)), c)
    return list(once.values())


def same(a, b):
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def named(folder):
    """The ComfyUI that the user names: its own folder, or the one that holds it, as in ComfyUI portable."""
    folder = Path(os.path.expandvars(str(folder).strip().strip('"\''))).expanduser().absolute()
    app = desktop()
    if app and (same(folder, app.base) or same(folder, app.home)):
        return app
    beside = [folder.parent / "ComfyUI"] if folder.name.lower().startswith("python_embed") else []       # the Python of ComfyUI portable was named
    for p in (folder, folder / "ComfyUI", *beside):
        if is_comfy(p):
            return Comfy(p)
    raise Problem(f"There is no ComfyUI in {folder}.")


# ---- the user

def answer(question, otherwise):
    try:
        return input(question).strip()
    except EOFError:
        raise Problem(otherwise) from None


def choose(found, silent, new=None):
    """new: the folder for a ComfyUI of our own, if there is none. Then the answer can be None: install it there."""
    if len(found) == 1:
        return found[0]
    if not found and new and silent:
        return None
    if not found and new:
        folder = answer(f"ComfyUI was not found. Its folder, or Enter to install it into {new}: ", "ComfyUI was not found. Add --new to install it, or --comfyui FOLDER.")
        return named(folder) if folder else None
    if not found:
        if silent:
            raise Problem("ComfyUI was not found. Add --comfyui FOLDER.")
        return named(answer("ComfyUI was not found. Drag its folder into this window and press Enter: ", "ComfyUI was not found. Add --comfyui FOLDER."))
    if silent:
        raise Problem("There are several ComfyUIs. Add --comfyui with one of them:\n  " + "\n  ".join(str(c.base) for c in found))
    print("Which ComfyUI?")
    for i, c in enumerate(found, 1):
        print(f"  {i}  {c.base}" + ("  (runs now)" if c.python else ""))
    while True:
        n = answer(f"Number [1 to {len(found)}]: ", "Nobody answers here. Add --comfyui FOLDER.")
        if n.isdigit() and 1 <= int(n) <= len(found):
            return found[int(n) - 1]


# ---- its Python

def environment():
    """Without what belongs to the Python that runs this script."""
    return {**{k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__")}, "PYTHONUTF8": "1"}


def probe(python):
    """What this Python has, or None if it does not run."""
    try:
        out = subprocess.run([str(python), "-s", "-c", PROBE], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=180, env=environment()).stdout.decode("utf-8", "replace")
        return json.loads(next(line for line in out.splitlines() if line.startswith("MAGI2"))[5:])
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
        return None


def python_of(comfy, chosen=None):
    """The first Python that has PyTorch."""
    for p in [Path(chosen)] if chosen else comfy.pythons():
        has = probe(p)
        if has and has["torch"]:
            return p, has
    raise Problem(f"{chosen} has no PyTorch." if chosen else "ComfyUI's Python was not found. Add --python with the Python that runs ComfyUI.")


# ---- the nodes

def git(*arguments, folder=None):
    done = subprocess.run(["git", *(["-C", str(folder)] if folder else []), *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    text = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode:
        raise Problem(f"git: {text}")
    return text


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def noted(folder):
    try:
        return json.loads((folder / NOTE).read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def in_use(folder):
    """Windows keeps a library locked as long as ComfyUI runs."""
    for library in folder.glob("engine/*.dll"):
        try:
            with open(library, "r+b"):
                pass
        except PermissionError:
            return True
        except OSError:
            pass
    return False


def existing(nodes):
    """The folder with our nodes. Its name can have other capitals, or -main at the end, as in a ZIP from GitHub."""
    try:
        return next((p for p in sorted(nodes.iterdir()) if p.name.lower() in (NAME.lower(), NAME.lower() + "-main") and is_file(p / "nodes.py")), None)
    except OSError:
        return None


def how(nodes, has_git):
    """(what to do, its folder, the sentence for the user)"""
    old = existing(nodes)
    if not old:
        if os.path.lexists(nodes / NAME):
            raise Problem(f"{nodes / NAME} is there, but does not hold the nodes. Rename it, then start this again.")
        return ("clone" if has_git else "unpack"), nodes / NAME, f"Install the nodes into {nodes / NAME}"
    if old.is_symlink():
        return "keep", old, f"The nodes stay as they are: {old} is a link"
    if (old / ".git").exists():
        if not has_git:
            return "keep", old, f"The nodes stay as they are: git is needed to update {old}"
        try:
            changed, branch = git("status", "--porcelain", "--untracked-files=no", folder=old), git("rev-parse", "--abbrev-ref", "HEAD", folder=old)
        except Problem as e:
            return "keep", old, f"The nodes stay as they are. {e}"
        if changed or branch != "main":
            return "keep", old, f"The nodes stay as they are: {'you changed files' if changed else 'another branch is checked out'} in {old}"
        return "pull", old, f"Update the nodes in {old}"
    if (old / ".tracking").exists():
        return "keep", old, "The nodes came with ComfyUI Manager: update them there"
    return "unpack", old, f"Update the nodes in {old}"


def context():
    c = ssl.create_default_context()
    try:
        import certifi
        c.load_verify_locations(certifi.where())
    except Exception:
        pass
    return c


def fetch(url, file):
    for left in (3, 2, 1, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": NAME}), timeout=30, context=context() if url.startswith("https") else None) as got:
                file.seek(0)
                file.truncate()
                shutil.copyfileobj(got, file)
                size = got.headers.get("Content-Length")
                if size and int(size) != file.tell():
                    raise ConnectionError("the connection broke off")
                return
        except (OSError, http.client.HTTPException) as e:
            if not left:
                raise Problem(f"GitHub does not answer: {e}. Try again later.") from None
            time.sleep(2)


def move(a, b):
    """Windows: a virus scanner or the search holds new files for a moment."""
    for left in range(9, -1, -1):
        try:
            return os.rename(a, b)
        except PermissionError:
            if not left:
                raise Problem(f"{a} is in use. Close ComfyUI, then start this again.") from None
            time.sleep(1)


def beside(target, word):
    return target.with_name(f"{target.name}.{word}.disabled")        # ComfyUI skips folders with this end


def clear(folder):
    """Removes what an interrupted start left. git writes files that Windows does not delete at once."""
    def writable(remove, path, _):
        os.chmod(path, 0o700)
        remove(path)
    if folder.exists():
        shutil.rmtree(folder, onerror=writable)


def extract(url, folder):
    """A ZIP from GitHub into a new folder, without the first folder in it, NAME-main."""
    clear(folder)
    with tempfile.TemporaryFile() as f:
        fetch(url, f)
        if not zipfile.is_zipfile(f):
            raise Problem("Something else than the ZIP from GitHub arrived, perhaps the page of a proxy or a hotel's network. Try again in another network.")
        with zipfile.ZipFile(f) as z:
            for item in z.infolist():
                parts = item.filename.split("/")[1:]
                if item.is_dir() or not parts:
                    continue
                if any(p in ("", "..") or "\\" in p or ":" in p for p in parts):
                    raise Problem(f"Unexpected name in the ZIP: {item.filename}")
                path = folder.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as a, open(path, "wb") as b:
                    shutil.copyfileobj(a, b)


def unpack(target, url=ZIP):
    """Puts the new nodes beside the old ones, then changes the names. Returns the folder with the old ones if the user changed something in it."""
    new, old = beside(target, "new"), beside(target, "old")
    n = 1
    while old.exists():                                              # kept earlier
        n += 1
        old = beside(target, f"old{n}")
    extract(url, new)
    if not is_file(new / "nodes.py"):
        raise Problem("The ZIP from GitHub does not hold the nodes. Try again later.")
    files = {p.relative_to(new).as_posix(): sha(p) for p in sorted(new.rglob("*")) if p.is_file()}
    (new / NOTE).write_text(json.dumps(files, indent=0), "utf-8")
    keep = False
    if target.exists():
        before = noted(target)
        for p in target.rglob("*"):
            name = p.relative_to(target).as_posix()
            if not p.is_file() or name == NOTE or "__pycache__" in p.parts:
                continue
            if name not in files and name not in before:             # a file of the user's: it comes along
                (new / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, new / name)
            elif sha(p) not in (before.get(name), files.get(name)):
                keep = True
        move(target, old)
    try:
        move(new, target)
    except BaseException:
        if old.exists() and not target.exists():
            move(old, target)
        raise
    if old.exists() and not keep:
        shutil.rmtree(old, ignore_errors=True)
    return old if keep else None


def install(what, target):
    if what in ("pull", "unpack") and target.exists() and in_use(target):
        raise Problem("ComfyUI is running. Close it, then start this again.")
    if what == "clone":
        clear(beside(target, "new"))
        git("clone", "--depth", "1", REPO, str(beside(target, "new")))
        move(beside(target, "new"), target)
    elif what == "pull":
        print(git("pull", "--ff-only", folder=target).splitlines()[-1])
    elif what == "unpack":
        old = unpack(target)
        if old:
            print(f"Changed files of the nodes are kept in {old}")


def add(python, packages):
    """With pip, or with uv for an environment that uv made without pip."""
    pip = [str(python), "-s", "-m", "pip"]
    has_pip = not subprocess.run([*pip, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment()).returncode
    uv = None if has_pip else shutil.which("uv")
    if not has_pip and not uv:
        subprocess.run([str(python), "-s", "-m", "ensurepip"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment())
    if subprocess.run([uv, "pip", "install", "--python", str(python), *packages] if uv else [*pip, "install", *packages], env=environment()).returncode:
        raise Problem("The packages could not be installed. The message is above.")


# ---- a new ComfyUI, for a rented machine

def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, ValueError):
        return ""


def machine(folder):
    """Card and driver as the driver names them, RAM that this container may use, free space: before anything is installed."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout.decode()
        name, gb, driver = (x.strip() for x in out.splitlines()[0].rsplit(",", 2))
        card = dict(card=name, gb=round(float(gb) / 1024), driver=driver)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        card = dict(card=None, gb=0, driver=None)
    ram = [int(line.split()[1]) * 1024 for line in read("/proc/meminfo").splitlines() if line.startswith("MemTotal")]
    ram += [int(x) for x in (read("/sys/fs/cgroup/memory.max").strip(), read("/sys/fs/cgroup/memory/memory.limit_in_bytes").strip()) if x.isdigit()]
    while not folder.is_dir():
        folder = folder.parent
    return {**card, "ram": round(min(ram) / 2**30) if ram else None, "free": shutil.disk_usage(folder).free / 1e9}


def drive_speed(folder, size=2 << 30, piece=16 << 20):
    """GB/s that the drive reads without the system's cache, eight reads at once. None: not to be measured here."""
    if not hasattr(os, "O_DIRECT") or shutil.disk_usage(folder).free < 3 * size:
        return None
    import mmap
    from concurrent.futures import ThreadPoolExecutor
    f, path = tempfile.mkstemp(dir=folder, prefix="magi2_speed_")
    try:
        with open(f, "wb") as f:
            block = os.urandom(piece)
            for _ in range(size // piece):
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
        file = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            def one(i):
                with mmap.mmap(-1, piece) as room:
                    return os.preadv(file, [room], i * piece)
            start = time.monotonic()
            with ThreadPoolExecutor(8) as pool:
                done = sum(pool.map(one, range(size // piece)))
            return done / 1e9 / (time.monotonic() - start)
        finally:
            os.close(file)
    except OSError:
        return None
    finally:
        os.remove(path)


def check(folder):
    """What a machine is good for, before one pays for hours of it."""
    m = machine(folder)
    print(f"Card      {m['card'] or 'none'}" + (f", {m['gb']} GB, driver {m['driver']}" if m["card"] else ""))
    print(f"RAM       {m['ram'] or '?'} GB\nDrive     {m['free']:.0f} GB free in {folder}", end="", flush=True)
    speed = drive_speed(folder)
    print(f", reads {speed:.1f} GB/s" if speed else "")
    notes = [n for n in (old_driver(m["driver"]), wrong_card(m["card"], chip_of(m["card"]))) if n]
    if not m["card"]:
        notes.append("No NVIDIA card here.")
    has = [f"{key} {gb} GB" for key, gb in WHOLE.items() if gb + PACKAGES <= m["free"]]
    if has:
        print(f"Weights   {', '.join(has)} fit, with everything else")
    else:
        notes.append(f"The smallest weights need {WHOLE['mix'] + PACKAGES} GB with everything else.")
    if speed and speed >= FAST and WHOLE["w4a8"] + PACKAGES <= m["free"]:
        print("Choose    --weights w4a8: 4 bits, the best picture. This drive is fast enough for them")
    if speed and speed < 2 and (m["ram"] or 0) + m["gb"] < 150:
        notes.append("The drive is slow for this. More RAM or a local NVMe SSD makes clips much faster.")
    print("\n" + ("\n".join(notes) if notes else "This machine is right for MAGI-2."))
    return 1 if notes else 0


def old_driver(driver):
    try:
        return f"The driver is {driver}. The nodes need 580 or newer, and it cannot be changed from inside a container: take another machine." if driver and int(driver.split(".")[0]) < 580 else ""
    except ValueError:
        return ""


def chip_of(card):
    """The chip of cards that can be rented, by name. None: ask PyTorch."""
    words = (card or "").upper().replace("-", " ").split()
    return next((chip for name, chip in (("T4", (7, 5)), ("V100", (7, 0)), ("P100", (6, 0)), ("A100", (8, 0)), ("A30", (8, 0)), ("H100", (9, 0)), ("H200", (9, 0)), ("GH200", (9, 0)), ("B200", (10, 0))) if name in words), None)


def wrong_card(card, chip):
    return f"The kernels are made for RTX 30, 40 and 50, their workstation cards (A40, L4, L40S, RTX PRO) and the A100. They do not load on {card}." if chip and tuple(chip) not in ((8, 0), (8, 6), (8, 9)) and chip[0] != 12 else ""


def command(*words, **more):
    if subprocess.run([str(w) for w in words], env={**environment(), **more, "PIP_ROOT_USER_ACTION": "ignore", "PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}).returncode:
        raise Problem("The packages could not be installed. The message is above. Start this again to go on.")


def fitting(has):
    return bool(has and has["torch"] and has["cuda"] and not advice({**has, "chip": None}))


def new_comfy(home, here=False):
    """ComfyUI with its packages. here: into the Python that runs this script, if its PyTorch fits. Otherwise into ComfyUI/.venv. What is there stays, so it goes on after a stop."""
    if not is_comfy(home):
        half = home.with_name(home.name + ".new")
        if home.exists() and any(home.iterdir()):
            raise Problem(f"{home} is there, but does not hold ComfyUI. Rename it, then start this again.")
        clear(half)
        if shutil.which("git"):
            git("clone", "--depth", "1", COMFY, str(half))
        else:
            extract(COMFY + "/archive/refs/heads/master.zip", half)
        if home.exists():
            home.rmdir()
        move(half, home)
    if here and fitting(probe(sys.executable)):
        print("Packages for ComfyUI, about 1 minute ...", flush=True)
        command(sys.executable, "-m", "pip", "install", "-q", "-r", home / "requirements.txt")
        return Path(sys.executable)
    python = home / ".venv" / "bin" / "python"
    print("PyTorch and ComfyUI's packages, 2 to 10 minutes ...", flush=True)
    uv, tool = shutil.which("uv"), home / ".uv"                      # loads side by side, and needs no python3-venv
    if not uv and not is_file(tool / "bin" / "uv"):
        if subprocess.run([sys.executable, "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            raise Problem("This Python has no pip. Install it with: apt update && apt install -y python3-pip")
        command(sys.executable, "-m", "pip", "install", "-q", "--target", tool, "uv")
    uv = uv or tool / "bin" / "uv"
    if not is_file(python):
        command(uv, "venv", "-q", "--seed", "--python", sys.executable if sys.version_info >= (3, 10) else "3.12", home / ".venv")
    cache = home / ".uv-cache"                                       # stays after a stop, so the next start goes on. Afterwards it would only take 7 GB
    command(uv, "pip", "install", "--python", python, "-r", home / "requirements.txt", UV_CACHE_DIR=str(cache))
    shutil.rmtree(cache, ignore_errors=True)
    return python


# ---- starting ComfyUI

def answers(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system_stats", timeout=5) as got:
            return got.status == 200
    except (OSError, ValueError):
        return False


def address(port, listen):
    """How the user reaches ComfyUI from their own PC."""
    e, here = os.environ, f"http://127.0.0.1:{port}"
    if listen and e.get("RUNPOD_POD_ID"):
        return f"https://{e['RUNPOD_POD_ID']}-{port}.proxy.runpod.net  (the pod must expose HTTP port {port})"
    if listen and e.get(f"VAST_TCP_PORT_{port}") and e.get("PUBLIC_IPADDR"):
        return f"http://{e['PUBLIC_IPADDR']}:{e[f'VAST_TCP_PORT_{port}']}"
    if listen:
        return f"port {port} of this machine"
    if e.get("SSH_CONNECTION") or e.get("RUNPOD_POD_ID") or e.get("PUBLIC_IPADDR"):
        return f"{here}  after you connected from your PC with: ssh -L {port}:127.0.0.1:{port} ... (the rest as in the SSH command of your provider)"
    return here


def start(comfy, python, port, listen, more, patience=600):
    """Starts ComfyUI so that it goes on when this window is closed."""
    if answers(port):
        print(f"ComfyUI runs already: {address(port, listen)}\nAfter an update, restart it.")
        return 0
    path = comfy.base / "magi2_comfyui.log"
    words = [str(python), "main.py", "--port", str(port), *(["--listen"] if listen else []), *comfy.arguments, *more]
    with open(path, "wb") as log:
        program = subprocess.Popen(words, cwd=str(comfy.home), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env={**environment(), "PYTHONUNBUFFERED": "1"})
    print("Starting ComfyUI ...", flush=True)
    end = time.monotonic() + patience
    while not answers(port):
        if program.poll() is not None or time.monotonic() > end:
            raise Problem("ComfyUI did not start. The end of its log:\n" + "\n".join(path.read_text("utf-8", "replace").splitlines()[-15:]))
        time.sleep(1)
    print(f"\nOpen      {address(port, listen)}\nLog       {path}\nStop      kill {program.pid}")
    if listen:
        print("Whoever knows the address can use this ComfyUI.")
    return 0


# ---- all of it

def advice(has):
    """What will not work, before the weights are downloaded."""
    if not has["card"]:
        return "PyTorch finds no NVIDIA card. Install driver 580 or newer" + ("" if has["cuda"] else ", and PyTorch for CUDA 12.8 or newer") + "."
    if has["cuda"] and tuple(map(int, has["cuda"].split(".")[:2])) < (12, 8):
        return f"PyTorch is made for CUDA {has['cuda']}. The nodes need 12.8 or newer: update ComfyUI with its dependencies."
    return wrong_card(has["card"], has.get("chip"))


def options(arguments=None):
    p = argparse.ArgumentParser(description="Installs or updates the MAGI-2 nodes in ComfyUI, then downloads the weights.", epilog="These go to download.py: --weights mix, w4a8 (4 bits), qtip or ours, --folder FOLDER, --lora.")
    p.add_argument("--comfyui", help="ComfyUI's folder")
    p.add_argument("--python", help="the Python that runs ComfyUI")
    p.add_argument("--dry-run", action="store_true", help="only show what would happen")
    p.add_argument("--no-weights", action="store_true", help="only the nodes")
    p.add_argument("--yes", action="store_true", help="don't ask")
    p.add_argument("--check", action="store_true", help="only look at card, driver, RAM and drive")
    p.add_argument("--new", action="store_true", help="install ComfyUI into the folder where you are, if it has none (Linux)")
    p.add_argument("--this-python", action="store_true", help="with --new: use this Python if its PyTorch fits, instead of a new environment")
    p.add_argument("--start", nargs="?", const="", metavar="OPTIONS", help='start ComfyUI at the end, also with options of its own: --start="--lowvram"')
    p.add_argument("--listen", action="store_true", help="with --start: reachable from outside. Whoever knows the address can use it")
    p.add_argument("--port", type=int, default=8188, help="with --start (default: 8188)")
    return p.parse_known_args(arguments)


def run(given, rest):
    if given.check:
        return check(Path.cwd())
    print("Looking for ComfyUI ...", flush=True)
    home, new = Path.cwd() / "ComfyUI", given.new
    if given.new and WINDOWS:
        raise Problem("Install ComfyUI first: https://www.comfy.org/download")
    found = [Comfy(p) for p in (Path.cwd(), home) if is_comfy(p)][:1] if new else [] if given.comfyui else search(*places())         # new: here, even if there is another one elsewhere
    comfy = named(given.comfyui) if given.comfyui else choose(found, given.yes or given.dry_run or new, None if WINDOWS or (given.yes or given.dry_run) and not new else home)
    if comfy and new and same(comfy.home, home) and not given.python and not any(has and has["torch"] for has in map(probe, comfy.pythons())):
        comfy = None                                                 # an earlier start was interrupted
    python = given.python
    if not comfy:
        m = machine(home)
        print(f"Card      {m['card'] or 'none'}" + (f", {m['gb']} GB, driver {m['driver']}" if m["card"] else "") + f"\nRAM       {m['ram'] or '?'} GB\nDrive     {m['free']:.0f} GB free")
        notes = [n for n in (old_driver(m["driver"]), wrong_card(m["card"], chip_of(m["card"])), "" if m["free"] > WHOLE["mix"] + PACKAGES or given.no_weights else f"The smallest weights need {WHOLE['mix'] + PACKAGES} GB with everything else.") if n]
        print("".join(f"Note      {n}\n" for n in notes) + f"\n- Install ComfyUI with PyTorch into {home}, {PACKAGES} GB")
        if given.dry_run:
            print("\nNothing was changed.")
            return 0
        if not given.yes and answer("\nGo on? [Y/n] ", "Nobody answers here. Add --yes.").lower() not in ("", "y", "yes"):
            return 0
        try:
            python = new_comfy(home, given.this_python)
        except OSError as e:
            raise Problem(f"{home} cannot be written: {e}") from None
        comfy = Comfy(home)
    python, has = python_of(comfy, python)
    print(f"ComfyUI   {comfy.base}\nPython    {python} ({has['python']}, PyTorch {has['torch']})\nCard      {has['card'] or 'none'}" + (f", {has['gb']} GB" if has["card"] else ""))
    if advice(has):
        print("Note      " + advice(has))
    missing = [NEEDS[m] for m in has["missing"]]
    what, target, says = how(comfy.nodes, bool(shutil.which("git")))
    if WINDOWS and len(str(beside(target, "new"))) + 70 > 255:       # 70: our longest file name with its folders
        print("Note      The path of this folder is very long. If the nodes fail, move ComfyUI to a shorter one, such as C:\\ComfyUI.")
    print("\n" + "\n".join([f"- {says}", *([f"- Install {', '.join(missing)} from PyPI"] if missing else []), *([] if given.no_weights else ["- Show the weights and their size, and ask before the download"])]))
    weights = [str(python), "-s", str(target / "download.py"), "--comfyui", str(comfy.home), *rest, *comfy.arguments]
    if given.dry_run:
        if not given.no_weights and is_file(target / "download.py") and "--dry-run" in (target / "download.py").read_text("utf-8"):
            print(flush=True)
            subprocess.run([*weights, "--dry-run"], env=environment())
        print("\nNothing was changed.")
        return 0
    if (what != "keep" or missing) and not given.yes and answer("\nGo on? [Y/n] ", "Nobody answers here. Add --yes.").lower() not in ("", "y", "yes"):
        return 0
    if what != "keep":
        try:
            comfy.nodes.mkdir(parents=True, exist_ok=True)
            install(what, target)
        except OSError as e:
            raise Problem(f"{comfy.nodes} cannot be written: {e}") from None
    if missing:
        add(python, missing)
    print("The nodes are installed." + (" Restart ComfyUI." if what != "keep" and given.start is None else ""), flush=True)
    if not given.no_weights:
        print(flush=True)
        code = subprocess.run([*weights, *(["--yes"] if given.yes else [])], env=environment()).returncode
        if code:
            return code
    return 0 if given.start is None else start(comfy, python, given.port, given.listen, shlex.split(given.start))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")                     # an old console has no letter for every folder
    try:
        return run(*options())
    except Problem as e:
        print(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Start it again to go on.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
