"""Create and exercise the portable observation bench independently of the training checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
from subprocess import run
import json,re,sys,posixpath
ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results"/"lanes"
OUT=ROOT/"results"/"pulse"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def checksums(files):
    return ''.join(sha256(blob).hexdigest()+"  "+k+"\n" for k,blob in sorted(files.items())).encode()
def main(dry):
    old=BASE/"mini_lanes_lab.zip"
    assert digest(old)==read(BASE/"bundle.json")["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    prior=files.pop("SHA256SUMS")
    for row in prior.decode().splitlines():
        code,key=row.split(maxsplit=1)
        assert sha256(files[key]).hexdigest()==code
    assert len(prior.splitlines())==len(files)
    def add(p):files[p.relative_to(ROOT.parent).as_posix()]=p.read_bytes()
    for k in ("pulse_data","pulse_forest","pulse_live","pulse_rule","pulse_credit","pulse_verify","pulse_update","watch_metric","watch_alt"):add(ROOT/(k+".py"))
    for p in (OUT/"model").iterdir():
        if p.suffix in (".json",".npz",".onnx"):files["models/pulse/"+p.name]=p.read_bytes()
    for a in ("fit_plan.json","plan.json","credit_plan.json","cpu.json","tests.txt","tree_observer.zip","tiny.json","intervals.json","cases.json","update.json","update_plan.json","report.json","review.html","review.json"):add(OUT/a)
    for folder in ("tactile","touch_io","tactile_fit"):
        for p in (ROOT.parent/"hardware_v3"/folder).rglob("*"):
            if p.is_file() and not set(p.relative_to(ROOT.parent).parts)&{"tmp","__pycache__",".pytest_cache"} and p.suffix.lower() not in (".pyc",".dll",".exe"):add(p)
    for p in (OUT.parent/"g9").rglob("*"):
        if p.suffix in (".md",".json",".html",".zip") and not p.stem.startswith(("train_","test_","fresh_")):add(p)
    add(ROOT/"pulse_use.md")
    import re as rx
    # Keep the reference to the user-provided rules as text in the portable copy.
    fn="hardware_v3/tactile_fit/README.md"
    files[fn]=rx.sub(r"\[第一轮通知第 5 页\]\(<[^>]*>\)","第一轮通知第 5 页",files[fn].decode("utf8")).encode()
    for k in ("mechanical/light/inspection.json","near/inspection.json","electronics/parts/checks.json","electronics/measured.example.json","electronics/check_hardware.py"):
        p=ROOT.parent/"hardware_v3"/k
        assert files.get("hardware_v3/"+k,p.read_bytes())==p.read_bytes()
        add(p)
    files["README.md"]=("# Mini 294 双时点守门与触板联调包\n\n[前 A 打印盘](hardware_v3/tactile_fit/front_A.3mf) · [称重表](hardware_v3/tactile_fit/README.md) · [NumPy 候选](strategy_v2/results/pulse/tree_observer.zip) · [回放与接口](strategy_v2/pulse_use.md) · [双路局面](strategy_v2/results/pulse/review.html) · [金球复盘](strategy_v2/results/g9/review.html) · [试架](hardware_v3/tactile/README.md) · [采集](hardware_v3/touch_io/README.md)。下方保留前版说明。\n\n").encode()+files["README.md"]
    for k in files:
        if k.endswith(".md") and (k.startswith(("hardware_v3/tactile/","hardware_v3/tactile_fit/","hardware_v3/touch_io/","strategy_v2/results/g9/")) or k in ("strategy_v2/pulse_use.md","README.md")):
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
        for k in ("strategy_v2.pulse_verify","strategy_v2.lanes_verify","strategy_v2.watch_verify","hardware_v3.stop.dryrun","rival_vision.verify","hardware_v3.verify_stack"):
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
        with ZipFile(base/"strategy_v2/results/g9/g9_cpu.zip") as z:z.extractall(temp/"g9")
        invoke(["check.py"],temp/"g9")
        results["g9_cpu"]=dict(exit=0)
        print("g9_cpu OK",flush=True)
        sample=files["strategy_v2/pulse_use.md"].decode("utf8").split("```python\n",1)[1].split("```")[0]
        sample=sample.replace('loop.reset(golden=True)','assert len(car.reports)==2\nloop.reset(golden=True)')
        sample+="\nassert len(car.reports)==0\n"
        invoke(["-c","import sys;sys.path.insert(0,'.')\n"+sample],base)
        results["example"]=dict(exit=0)
        with ZipFile(base/"strategy_v2/results/pulse/tree_observer.zip") as z:z.extractall(temp/"tree")
        results["tree"]=json.loads(invoke(["check.py"],temp/"tree"))
        invoke(["hardware_v3/tactile_fit/weigh.py"],base)
        results["weigh"]=dict(exit=0)
        if not dry:
            archive=OUT/"mini_pulse_lab.zip"
            target.replace(archive)
            manifest=dict(base=digest(old),files=len(files),size=archive.stat().st_size,sha256=digest(archive),tests=results)
            (OUT/"bundle.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),"utf8")
            print(manifest["files"],manifest["size"],manifest["sha256"])
if __name__=="__main__":main("--dry" in sys.argv)
