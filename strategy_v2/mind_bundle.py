"""Bundle just the lab controller and hardware sources, then run offline I/O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import subprocess
import sys

from strategy_v2.feint_package import checksums

HOME=Path(__file__).resolve().parents[1]
OUT=HOME/"strategy_v2"/"results"/"mind"


def build():
    with ZipFile(OUT/"mind_lab.zip") as z:
        files={k:z.read(k) for k in z.namelist()}
    expected=files.pop("SHA256SUMS")
    assert checksums(files)==expected
    for file in (HOME/"hardware_v3").rglob("*"):
        if file.is_file() and "__pycache__" not in file.parts and file.suffix not in (".pyc",".exe"):
            files[file.relative_to(HOME).as_posix()]=file.read_bytes()
    for key in ("arena.py","localization.py"):
        files[key]=(HOME/key).read_bytes()
    for src in HOME.glob("*7709066092906025232.pdf"):
        files[src.name]=src.read_bytes()
    intro=("# Mini 麦轮版实验总包\n\n先看[硬件选型与装配](hardware_v3/README.md)。保留原车四孔待实测。"
           "从解压后的根目录执行 `python -m hardware_v3.verify_stack` 可做无串口离线联调。\n\n")
    files["README.md"]=intro.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as d:
        tmp=Path(d)
        with ZipFile(tmp/"kit.zip","x",ZIP_DEFLATED) as z:
            for k,b in sorted(files.items()):
                z.writestr(k,b)
        with ZipFile(tmp/"kit.zip") as z:
            z.extractall(tmp/"check")
        p=subprocess.run([sys.executable,"-m","hardware_v3.verify_stack"],cwd=tmp/"check",
                         text=True,capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        data=json.loads(p.stdout)
        (tmp/"kit.zip").replace(OUT/"mini_mec_lab.zip")
        size=(OUT/"mini_mec_lab.zip").stat().st_size
        meta=dict(bytes=size,files=len(files),tests=data)
        (OUT/"bundle.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        print(meta)


if __name__=="__main__":
    build()
