"""Create a CPU-only shadow kit with no code capable of commanding a car."""
from strategy_v2.reserve_pack import read,checksums,digest,ROOT
from tempfile import TemporaryDirectory
from pathlib import Path
from subprocess import run
from zipfile import ZipFile,ZIP_DEFLATED
import json,sys
OUT=ROOT/"results/g19"
SMOKE="""from pathlib import Path
import hashlib,sys
root=Path(__file__).resolve().parent
for row in (root/'SHA256SUMS').read_text('utf8').splitlines():
    key,file=row.split(maxsplit=1)
    if key!=hashlib.sha256((root/file).read_bytes()).hexdigest():raise ValueError(file)
sys.path.insert(0,str(root))
sys.modules.update({k:None for k in ('torch','sklearn','warp','mujoco','mujoco_warp','scipy','cv2')})
from strategy_v2.g19_check import run
run()
"""
def main():
    with ZipFile(OUT.parent/"g18/g18_cpu.zip") as z:
        assert z.testzip() is None
        files={k:z.read(k) for k in z.namelist() if k.startswith("strategy_v2/")}
        files['strategy_v2/__init__.py']=(ROOT/'__init__.py').read_bytes()
        assert all(v==(ROOT.parent/k).read_bytes() for k,v in files.items())
    def add(p):files[p.relative_to(ROOT.parent).as_posix()]=p.read_bytes()
    for k in ("g18_data","g18_run","g19_run","g19_live","g19_online","g19_check"):add(ROOT/(k+".py"))
    for k in ("study.json","fit.json","examples.json","sessions.json",*read(OUT/"fit.json")["weights"]):add(OUT/k)
    files["README.md"]=(OUT/"PORTABLE.md").read_text("utf8").replace("](../../g","](strategy_v2/g").encode()
    files["smoke.py"]=SMOKE.encode()
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as folder:
        loc=Path(folder);file=loc/"g19_cpu.zip"
        with ZipFile(file,"x",ZIP_DEFLATED,compresslevel=6) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
        with ZipFile(file) as z:
            assert z.testzip() is None
            z.extractall(loc)
        run([sys.executable,"-B","-I","smoke.py"],cwd=loc,check=True)
        data=run([sys.executable,"-B","-m","strategy_v2.g19_online","--example","0"],cwd=loc,capture_output=True,check=True)
        items=[json.loads(r) for r in data.stdout.splitlines()]
        assert len(items)==3 and all(z["executed"] is False for z in items)
        assert items[-1]["next"] is None
        info=dict(bytes=file.stat().st_size,sha256=digest(file),files=len(files))
        print(info)
        if (OUT/file.name).exists():raise FileExistsError(file.name)
        file.replace(OUT/file.name)
        (OUT/"cpu.json").write_text(json.dumps(info,indent=2),"utf8")
        (OUT/(file.name+".sha256")).write_text(info["sha256"]+"  "+file.name+"\n","ascii")
if __name__=="__main__":main()
