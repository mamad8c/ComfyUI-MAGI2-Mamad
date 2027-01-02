"""Downloads the files of MAGI-2 without a browser, and goes on where it stopped. Run it with ComfyUI's Python, in the ComfyUI folder:

    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py             shows what is missing, asks once, downloads
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --yes       without the question
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --dry-run   only shows what is missing
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --refiner   only the files of the Refiner
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --upscaler  only the two small networks for Small Steps
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --add PATH  downloads nothing: the files of MAGI-2 there stay where they are and stand in ComfyUI's lists
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --preview   only the small decoder for a sharper preview
    python custom_nodes/ComfyUI-MAGI2-Mamad/download.py --help      other weights, another folder

If you start ComfyUI with --base-directory, --models-directory or --extra-model-paths-config, add the same here."""
import argparse
import importlib
import itertools
import os
import shutil
import sys
import time
import types
from pathlib import Path

PACK = Path(__file__).resolve().parent


def options(download):
    size = {key: download.gb(sum(download.FILES[f].size for f in files)) for key, (files, *_) in download.WEIGHTS.items()}
    p = argparse.ArgumentParser(description="Downloads the files of MAGI-2 into ComfyUI's model folders. It goes on where it stopped.", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="weights:\n" + "\n".join(f"  {key:10} {size[key]:>7}  {says}" for key, (_, says, *_) in download.WEIGHTS.items()) +
                                "\n\nWith ComfyUI's own --base-directory, --models-directory or --extra-model-paths-config, add the same here.")
    p.add_argument("--weights", choices=list(download.WEIGHTS), help="default: w4a8 if the drive has the room and is known to read 7 GB/s, otherwise mix")
    p.add_argument("--folder", help="where the weights go, also on another drive")
    p.add_argument("--lora", action="store_true", help="also Alissonerdx's LoRA for 8 steps")
    p.add_argument("--refiner", nargs="?", const="int8", choices=("int8", "bf16"), help="only the files of 'Refiner'. bf16: its unpacked version")
    p.add_argument("--upscaler", action="store_true", help="only the two small networks for 'Small Steps'")
    p.add_argument("--add", metavar="PATH", action="append", help="files you have already, on any drive: a file, a folder or an index.json. They stay there and stand in ComfyUI's lists")
    p.add_argument("--preview", action="store_true", help="only the small decoder for a sharper preview")
    p.add_argument("--yes", action="store_true", help="don't ask")
    p.add_argument("--dry-run", action="store_true", help="only show what is missing")
    p.add_argument("--comfyui", help="ComfyUI's folder, if these nodes aren't in its custom_nodes")
    return p.parse_known_args()


def comfyui(folder, arguments):
    """ComfyUI's list of model folders, read as at its start."""
    places = [Path(folder)] if folder else [Path(os.path.abspath(__file__)).parents[2], PACK.parents[1], Path.cwd()]            # the nodes can be a link
    home = next((p.resolve() for p in places if (p / "folder_paths.py").is_file()), None)
    if not home:                                                     # ComfyUI Desktop keeps its program elsewhere
        if not (PACK / "installer.py").is_file():                    # a copy from ComfyUI Manager
            sys.exit("ComfyUI was not found. Add --comfyui FOLDER, or press Download in 'Load Model'.")
        installer = importlib.import_module("magi2_pack.installer")
        try:
            app = installer.named(folder) if folder else installer.desktop()
        except installer.Problem as e:
            sys.exit(str(e))
        if not app:
            sys.exit("ComfyUI was not found. Add --comfyui FOLDER.")
        home, arguments = app.home, [*app.arguments, *arguments]
    sys.path.insert(0, str(home))
    sys.argv = ["main.py", *arguments]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    from comfy.cli_args import args
    from utils.extra_config import load_extra_path_config
    for config in [home / "extra_model_paths.yaml", *itertools.chain(*(args.extra_model_paths_config or ()))]:
        if os.path.isfile(config):
            load_extra_path_config(str(config))
    return home


def add_folder(home, folder, silent):
    """Lets ComfyUI look into this folder too: with a new extra_model_paths.yaml. One that is there belongs to the user."""
    config, folder = home / "extra_model_paths.yaml", os.path.abspath(os.path.expanduser(folder))
    text = "magi2:\n    diffusion_models: '" + folder.replace("'", "''") + "'\n"
    if config.exists() or not os.access(home, os.W_OK):
        sys.exit(f"ComfyUI does not look into this folder yet. Add these lines to {config}, then start this again:\n\n{text}")
    if not (silent or reply(f"ComfyUI does not look into {folder} yet. Write that into {config}? [Y/n] ").lower() in ("", "y", "yes")):
        sys.exit(0)
    os.makedirs(folder, exist_ok=True)
    config.write_text(text, "utf-8")
    from utils.extra_config import load_extra_path_config
    load_extra_path_config(str(config))


def reply(question):
    try:
        return input(question).strip()
    except EOFError:
        sys.exit("\nNobody answers here. Add --yes.")


def roomy(need):
    """Windows: the other drives with enough space."""
    if os.name != "nt" or not (PACK / "installer.py").is_file():
        return []
    found = []
    for d in importlib.import_module("magi2_pack.installer").drives():
        try:
            found += [(str(d), shutil.disk_usage(d).free)]
        except OSError:                                              # locked by BitLocker, or gone
            pass
    return [(d, free) for d, free in found if free > need]


def line(download, s):
    """41 of 135 GB, 850 MB/s, 2 min left"""
    if s["waiting"]:
        return f"No connection, trying again: {s['waiting']}"
    if s["checking"] is not None:
        return f"Checking {s['file']}: {s['checking']:.0%}"
    left = s["left"]
    left = "" if left is None else f", {left // 3600:.0f} h {left % 3600 // 60:.0f} min left" if left >= 3600 else f", {left / 60:.0f} min left" if left >= 90 else f", {left:.0f} s left"
    done = s["done"] / 1e9
    return f"{done:.{0 if done >= 9.95 else 1}f} of {download.gb(s['total'])}, {s['speed'] / 1e6:.0f} MB/s{left}"


def index(there, folder):
    """The number of this folder among ComfyUI's folders for the weights."""
    return next((i for i, f in enumerate(there["folders"]["diffusion_models"]) if os.path.normcase(os.path.realpath(f)) == os.path.normcase(os.path.realpath(folder))), None)


def show(download, a):
    print(f"Missing: {download.gb(a['need'])}. {a['why']}")
    for f in a["files"]:
        print(f"  {download.gb(f['size']):>7}  {f['name']}  ->  {f['folder']}" + (f"  ({download.gb(f['begun'])} are there)" if f["begun"] else ""))


def follow(download, job):
    """Shows how far it is, until it ends."""
    wide, told, live = 0, 0, sys.stdout.isatty()
    try:
        while job.thread.is_alive():
            job.thread.join(.5 if live else 1)
            if live or time.monotonic() - told > 30:                 # into a log: every 30 seconds
                text, told = line(download, job.status()), time.monotonic()
                print(f"\r{text:{wide}}" if live else text, end="" if live else "\n", flush=True)
                wide = len(text)
    except KeyboardInterrupt:
        job.stop.set()
        job.thread.join(60)                                          # the last seconds go onto the disk
        print("\nStopped. The same command goes on from here.")
        sys.exit(130)
    print()
    if job.state != "done":
        sys.exit(job.error or "Stopped.")


def extra(download, name, values, weights, given):
    """The files of one node, which no other download brings along."""
    plan, a = download.survey_extra(name, values, weights)
    if not plan:
        print("The files are there.")
        return
    show(download, a)
    if given.dry_run:
        return
    if a["lack"]:
        sys.exit(1)
    if given.yes or reply("\nDownload? [Y/n] ").lower() in ("", "y", "yes"):
        follow(download, download.start_extra(name, values, weights))
        print("The files are there. Refresh ComfyUI's page and press Run.")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")                     # an old console has no letter for every folder
    pack = types.ModuleType("magi2_pack")
    pack.__path__ = [str(PACK)]
    sys.modules["magi2_pack"] = pack
    download = importlib.import_module("magi2_pack.engine.download")
    given, rest = options(download)
    home = comfyui(given.comfyui, rest)
    try:
        nodes = importlib.import_module("magi2_pack.nodes")
    except ImportError as e:
        sys.exit(f"{e}. Use the Python that runs ComfyUI.")
    from magi2_pack.engine import anywhere
    anywhere.join()                                                  # what was added before needs no download
    if given.add:
        try:
            for path in given.add:
                for x in anywhere.add(path, nodes.listed, nodes.why_not):
                    print(f"{'Added' if x['new'] else 'Already in the list'}: {x['name']} ({x['says']})" + (f". {x['problem']}" if x["problem"] else ""))
        except anywhere.Unusable as e:
            sys.exit(str(e))
        print("Refresh ComfyUI's page: the files stand in its lists.")
        return
    if given.refiner or given.upscaler:
        try:
            if given.refiner:
                node = importlib.import_module("magi2_pack.refiner_node")
                extra(download, "refiner", [node.AUTO if given.refiner == "int8" else download.REFINER["refiner_bf16"].name], None, given)
            if given.upscaler:
                node = importlib.import_module("magi2_pack.small_node")
                extra(download, "upscaler", [download.upscaler(1, 8), download.upscaler(6, 8)], None, given)
        except download.Failed as e:
            sys.exit(str(e))
        return
    there, folder, weights = nodes.installed(), given.folder, given.weights
    while True:
        where = None
        if folder:
            where = index(there, folder)
            if where is None and given.dry_run:
                sys.exit(f"ComfyUI does not look into {folder} yet. Without --dry-run, this adds it.")
            if where is None:
                add_folder(home, folder, given.yes)
                there = nodes.installed()
                where = index(there, folder)
        choice = dict(weights=weights, where=where, lora=given.lora)
        if given.preview:
            there["have"] |= {"weights", "lora", *download.ALWAYS}   # nothing but the decoder
            choice = dict(preview=True)
        plan, a = download.survey(there, **choice)
        if not plan:
            print("All files are there.")
            return
        show(download, a)
        if given.dry_run:
            return
        if a["lack"] and (given.yes or not sys.stdin.isatty()):
            sys.exit(1)
        if given.yes:
            break
        if a["weights"]:
            print("\nWeights:")
            for c in a["choices"]:
                print(f"  {c['key']:10} {download.gb(c['size']):>7}  {c['says']}" + ("" if c["fits"] else ", too large for this drive") + ("  <-" if c["key"] == a["weights"] else ""))
            for d, free in roomy(a["need"]):
                print(f"  {d:10} {download.gb(free):>7}  free on this drive")
        others = ", or other weights, or a folder on another drive" if a["weights"] else ""
        said = reply((f"\nOther weights, or a folder on another drive [Enter: stop]: " if a["lack"] else f"\nDownload? [Y/n{others}] "))
        if said.lower() in ("n", "no") or a["lack"] and not said:
            return
        if said.lower() in ("", "y", "yes"):
            if not a["lack"]:
                break
        elif said in download.WEIGHTS:
            weights = said
        elif os.path.isabs(os.path.expanduser(said.strip('"\''))):
            folder = os.path.expanduser(said.strip('"\''))
            if os.path.dirname(folder) == folder:                    # a drive alone
                folder = os.path.join(folder, "MAGI-2")
        else:
            print(f"{said} is neither one of these weights nor a folder.")
    follow(download, download.start(there, **choice))
    print("Everything is there. Start ComfyUI, or refresh its page, and press Run.")


if __name__ == "__main__":
    main()
