"""Build the Windows folder with the project's Python. Use --assets for UI-only changes."""
import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


GAME = Path(__file__).resolve().parent
ROOT = GAME.parent
PACK = GAME / ".pack"
TOOLS = PACK / "tools"
TARGET = GAME / "release" / "Yifeng"
NAME = "Yifeng"


def icon(path):
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (320, 320))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((4, 4, 316, 316), radius=67, fill="#08101b")
    for color, points in [
        ("#ffbc37", [(3, 8), (53, 8), (40, 21), (23, 21), (18, 27), (37, 27),
                     (24, 41), (3, 41), (18, 23), (0, 23)]),
        ("white", [(61, 8), (75, 8), (48, 35), (68, 35), (26, 65), (9, 65),
                   (38, 41), (30, 41)])
    ]:
        draw.polygon([(26+3.6*x, 30+3.6*y) for x,y in points], fill=color)
    image.save(path, sizes=[(n,n) for n in (16,24,32,48,64,128,256)])


def freeze():
    if not (TOOLS/"PyInstaller").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(TOOLS),
                        "pyinstaller==6.22.3", "pyinstaller-hooks-contrib==2026.11"], check=True)
    folder = Path(tempfile.mkdtemp(prefix="build-", dir=PACK))
    src = folder / "src"
    src.mkdir()
    sys.path.insert(0, str(ROOT))
    from win_lab.warp_match import DT, field_mjcf
    import mujoco
    import onnxruntime
    # Export the original rigid-body model now. No training-only package is
    # needed to reconstruct this constant XML at launch.
    (src/"win_lab").mkdir()
    (src/"win_lab/__init__.py").touch()
    (src/"win_lab/warp_match.py").write_text(
        f"DT = {DT!r}\n\ndef field_mjcf():\n    return {field_mjcf()!r}\n", encoding="utf8")
    for name in ("game/__init__.py", "game/server.py", "game/match.py", "arena.py",
                 "perception.py", "vision/tracking.py", "strategy_v2/__init__.py",
                 "strategy_v2/exit_gates.py", "strategy_v2/exit_live.py", "strategy_v2/portable_runtime.py"):
        (src/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, src/name)
    (src/"vision/__init__.py").touch()
    shutil.copytree(ROOT/"strategy_v2/portable", src/"strategy_v2/portable", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(GAME/"desktop.py", src/"desktop.py")
    icon(src/"app.ico")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TOOLS)
    env["PYINSTALLER_CONFIG_DIR"] = str(PACK / "cache")
    base = Path(sys.base_prefix)
    env["PATH"] = os.pathsep.join([str(base), str(base/"Library/bin"), env["PATH"]])
    args = [sys.executable, "-m", "PyInstaller", "--onedir", "--windowed", "--noupx",
            "--name", NAME, "--icon", "app.ico", "--distpath", str(folder/"out"),
            "--workpath", str(folder/"work"), "--add-binary",
            str(Path(mujoco.__file__).parent/"mujoco.dll")+";mujoco"]
    for dll in (Path(onnxruntime.__file__).parent/"capi").glob("*.dll"):
        args.extend(["--add-binary", f"{dll};onnxruntime/capi"])
    for mod in ("numba", "warp", "torch", "onnx", "scipy", "pandas", "matplotlib",
                "cv2", "PIL", "IPython", "setuptools", "mujoco.rendering", "mujoco._render",
                "glfw", "OpenGL", "tensorflow", "sympy", "pytest", "tkinter", "sklearn"):
        args.extend(["--exclude-module", mod])
    print("Building", folder, flush=True)
    subprocess.run(args+["desktop.py"], cwd=src, env=env, check=True)
    shutil.copytree(folder/"out"/NAME, TARGET, dirs_exist_ok=True)
    for file in ("psro_league/br_round_2/policy_best.onnx", "ppo_generalist/policy_best.onnx",
                 "dynamic_guard/weights.json", "dynamic_guard/selection.json",
                 "dynamic_guard/trail/weights.json", "dynamic_guard/trail/selection.json"):
        name = Path("strategy_v2/results")/file
        out = TARGET/"_internal"/name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, out)
    copy_licenses()


def copy_licenses():
    notices = TARGET / "licenses"
    notices.mkdir(exist_ok=True)
    shutil.copy2(Path(sys.base_prefix)/"LICENSE_PYTHON.txt", notices)
    for license_file in TOOLS.glob("pyinstaller-*.dist-info/licenses/COPYING.txt"):
        shutil.copy2(license_file, notices / "PyInstaller-bootloader-COPYING.txt")
    for package in ("numpy", "onnxruntime", "mujoco", "mujoco-core", "websockets",
                    "psutil", "PyYAML", "charset-normalizer", "typing_extensions"):
        dist = metadata.distribution(package)
        for file in dist.files or ():
            if file.name.lower().startswith(("license", "thirdparty", "notice", "copying")):
                shutil.copy2(dist.locate_file(file), notices/f"{package}-{dist.version}-{file.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", action="store_true")
    args = parser.parse_args()
    PACK.mkdir(parents=True, exist_ok=True)
    if not args.assets:
        freeze()
    shutil.copytree(GAME/"dist", TARGET/"dist", dirs_exist_ok=True)
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(("PYTHON","CONDA","VIRTUAL_ENV"))}
    env["PATH"] = os.environ["SystemRoot"] + r"\System32"
    test = PACK / "check.json"
    result = subprocess.run([str(TARGET/(NAME+".exe")), "--check", "--report", str(test)],
                            cwd=PACK, timeout=65, env=env)
    if test.exists():
        print(test.read_text("utf8"))
    result.check_returncode()
    print(TARGET)


if __name__ == "__main__":
    main()
