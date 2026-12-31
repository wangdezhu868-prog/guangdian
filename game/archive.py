"""Archive the portable game. Check the extracted copy away from project files."""
from pathlib import Path
import json
import hashlib
import os
from tempfile import TemporaryDirectory
import zipfile
import subprocess
import shutil

base=Path(__file__).resolve().parent
folder=base/"release"/"Yifeng"
dest=folder.parent/"Yifeng-Windows-x64.zip"
guide=base/"开始游戏.txt"
shutil.copy2(guide,folder/guide.name)
for src in (base/"dist").iterdir():
    if src.is_file() and src.read_bytes()!=(folder/"dist"/src.name).read_bytes():
        raise RuntimeError("Run game/pack_win.py --assets first")
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.name!="self-test.json":
            z.write(f,f.relative_to(folder.parent))
with TemporaryDirectory(prefix="Yifeng-") as work:
    with zipfile.ZipFile(dest) as z:
        z.extractall(work)
    d=Path(work)/folder.name
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(("PYTHON","CONDA","VIRTUAL_ENV"))}
    env["PATH"]=os.environ["SystemRoot"]+r"\System32"
    subprocess.run([str(d/"Yifeng.exe"),"--check"],cwd=d,env=env,check=True,timeout=60)
    result=json.loads((d/"self-test.json").read_text("utf8"))
    assert result["ok"] and result["frozen"] and result["gold"]
    print(result)
digest=hashlib.sha256(dest.read_bytes()).hexdigest()
dest.with_suffix(".sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
print(dest, dest.stat().st_size, digest)
