"""Create and exercise the portable observation bench independently of the training checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
from subprocess import run
import json,re,sys,posixpath
ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results"/"watch"
OUT=ROOT/"results"/"lanes"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def checksums(files):
    return ''.join(sha256(blob).hexdigest()+"  "+k+"\n" for k,blob in sorted(files.items())).encode()
def main(dry):
    old=BASE/"mini_watch_lab.zip"
    assert digest(old)==read(BASE/"bundle.json")["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    prior=files.pop("SHA256SUMS")
    for row in prior.decode().splitlines():
        code,key=row.split(maxsplit=1)
        assert sha256(files[key]).hexdigest()==code
    assert len(prior.splitlines())==len(files)
    def add(p):files[p.relative_to(ROOT.parent).as_posix()]=p.read_bytes()
    for k in ("lanes_motion","lanes_verify","lanes_log","lanes_live"):add(ROOT/(k+".py"))
    for p in (OUT/"model").iterdir():
        if p.suffix in (".npz",".json",".onnx"):files["models/lanes/"+p.name]=p.read_bytes()
    for a in ("fit.json","plan.json","cpu.json","scout_plan.json","tests.txt"):add(OUT/a)
    for folder in ("dummy","stop"):
        for p in (ROOT.parent/"hardware_v3"/folder).rglob("*"):
            if p.is_file() and not set(p.relative_to(ROOT.parent).parts)&{"tmp","__pycache__",".pytest_cache"} and p.suffix.lower() not in (".pyc",".dll",".exe"):add(p)
    for p in (OUT.parent/"g8").rglob("*"):
        if p.suffix in (".md",".json",".html",".zip") and not p.stem.startswith(("train_","test_","fresh_")):add(p)
    if not dry:
        for k in ("audit.json","scout.json","review.html","residual.json"):add(OUT/k)
        add(ROOT/"lanes_use.md")
        files["README.md"]=("# Mini 294 · 预判、让行和金球接触\n\n先读[当前联调说明](strategy_v2/lanes_use.md)。"
           "[七路复盘](strategy_v2/results/lanes/review.html) · [金球 G8](strategy_v2/results/g8/review.html) · "
           "[D06 假车](hardware_v3/dummy/README.md) · [刹停台架](hardware_v3/stop/README.md)。下方保留旧版本说明。\n\n").encode()+files["README.md"]
    for k in files:
        if k.endswith(".md") and (k.startswith(("hardware_v3/dummy/","hardware_v3/stop/","strategy_v2/results/g8/")) or k in ("strategy_v2/lanes_use.md","README.md")):
            for l in re.findall(r'\]\(([^)]+)\)',files[k].decode("utf8")):
                if '://' in l:continue
                j=posixpath.normpath(posixpath.join(posixpath.dirname(k),l.strip('<>').split('#')[0]))
                assert j in files or any(z.startswith(j+'/') for z in files),(k,j)
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as t:
        temp=Path(t)
        target=temp/"new.zip"
        base=temp/"lab"
        with ZipFile(target,"x",ZIP_DEFLATED) as z:
            for k,data in sorted(files.items()):z.writestr(k,data)
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist())==len(files)
            assert all(z.read(k)==data for k,data in files.items())
            z.extractall(base)
        results={}
        def invoke(cmd,cwd):
            a=run([sys.executable,"-I",*cmd],cwd=cwd,capture_output=True)
            if a.returncode:raise RuntimeError((a.stdout+a.stderr).decode("utf8","replace")[-1200:])
            return a.stdout.decode("utf8","replace")
        for k in ("strategy_v2.lanes_verify","strategy_v2.watch_verify","hardware_v3.stop.dryrun","rival_vision.verify","hardware_v3.verify_stack"):
            prefix=("import sys,runpy;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));"
               "sys.modules.update({k:None for k in ('torch','warp','scipy','ultralytics','sklearn','mujoco')});sys.argv=['run'];")
            if k.endswith("dryrun"):prefix+="sys.argv+=['--out','dryrun_checked.json'];"
            s=invoke(["-c",prefix+"runpy.run_module('"+k+"',run_name='__main__')"],base)
            results[k]=dict(exit=0) if k.endswith("dryrun") else json.loads(s.splitlines()[-1])
            print(k,"OK",flush=True)
        with ZipFile(base/"strategy_v2/results/g8/g8_cpu.zip") as z:z.extractall(temp/"g8")
        invoke(["check.py"],temp/"g8")
        results["g8_cpu"]=dict(exit=0)
        print("g8_cpu OK",flush=True)
        if not dry:
            archive=OUT/"mini_lanes_lab.zip"
            target.replace(archive)
            manifest=dict(base=digest(old),files=len(files),size=archive.stat().st_size,sha256=digest(archive),tests=results)
            (OUT/"bundle.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),"utf8")
            print(manifest["files"],manifest["size"],manifest["sha256"])
if __name__=="__main__":main("--dry" in sys.argv)
