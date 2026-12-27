"""Create and exercise the portable observation bench independently of the training checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
from subprocess import run
import json,re,sys,posixpath
ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results"/"relay"
OUT=ROOT/"results"/"reserve"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def checksums(files):
    return ''.join(sha256(blob).hexdigest()+"  "+k+"\n" for k,blob in sorted(files.items())).encode()
def main(dry):
    old=BASE/"mini_relay_lab.zip"
    assert digest(old)==read(BASE/"bundle.json")["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    prior=files.pop("SHA256SUMS")
    for row in prior.decode().splitlines():
        code,key=row.split(maxsplit=1)
        assert sha256(files[key]).hexdigest()==code
    assert len(prior.splitlines())==len(files)
    def add(p):files[p.relative_to(ROOT.parent).as_posix()]=p.read_bytes()
    for k in ("reserve_live","reserve_inputs","reserve_verify","reserve_tree","reserve_play","reserve_backward","reserve_back_live","reserve_log","reserve_stream_test","reserve_check","reserve_arena","reserve_brake"):add(ROOT/(k+".py"))
    for p in (OUT/"model").iterdir():
        if p.suffix in (".json",".npz",".onnx"):files["models/reserve/"+p.name]=p.read_bytes()
    for a in ("protocol.json","design.json","data.json","selection.json","report.json","review.html","review.json","diagnosis.json","backward.json","stream.json","制动差异.md","tests.txt","cpu.json"):add(OUT/a)
    for folder in ("coast","coast_io"):
        for p in (ROOT.parent/"hardware_v3"/folder).rglob("*"):
            if p.is_file() and not set(p.relative_to(ROOT.parent).parts)&{"tmp","__pycache__",".pytest_cache"} and p.suffix.lower() not in (".pyc",".dll",".exe"):add(p)
    for p in (OUT.parent/"g11").rglob("*"):
        if p.suffix in (".md",".json",".html",".zip"):add(p)
    with ZipFile(OUT.parent/"g11"/"g11_cpu.zip") as z:
        for k in z.namelist():
            if k.startswith("strategy_v2/"):
                if k=="strategy_v2/__init__.py" and k in files and not z.read(k):continue
                assert k not in files or files[k]==z.read(k),k
                files[k]=z.read(k)
    add(ROOT.parent/"vision/glyphs.npz")
    add(ROOT/"reserve_use.md")
    fn="hardware_v3/coast_io/CPU.md"
    files[fn]=("[独立包下载与解压](coast_cpu.zip)　以下文件路径位于压缩包内部。\n\n"+re.sub(r"\[([^\]]+)\]\(([^\)]+)\)",r"\1  `\2`",files[fn].decode("utf8"))).encode()
    fn="hardware_v3/coast/README.md"
    files[fn]=re.sub(r"\[([^\]]+)\]\(<[^>]*\.pdf#page=\d+>\)",r"\1",files[fn].decode("utf8")).encode()
    files["README.md"]=("# Mini 294 三次战术选择与静止结算\n\n[从这里开始](strategy_v2/reserve_use.md) · [常规复盘](strategy_v2/results/reserve/review.html) · [金球专项](strategy_v2/results/g11/review.html) · [滑行试验](hardware_v3/coast/README.md) · [采集与拟合](hardware_v3/coast_io/README.md)。下方保留此前各版说明。\n\n").encode()+files["README.md"]
    for k in files:
        if k.endswith(".md") and (k.startswith(("hardware_v3/coast","strategy_v2/results/g11/","strategy_v2/results/reserve/")) or k in ("strategy_v2/reserve_use.md","README.md")):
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
        for k in ("strategy_v2.relay_verify","strategy_v2.reserve_verify"):
            prefix=("import sys,runpy;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));"
               "sys.modules.update({k:None for k in ('torch','warp','scipy','ultralytics','sklearn','mujoco')});sys.argv=['run'];")
            if k.endswith("dryrun"):prefix+="sys.argv+=['--out','dryrun_checked.json'];"
            s=invoke(["-c",prefix+"runpy.run_module('"+k+"',run_name='__main__')"],base)
            results[k]=dict(exit=0) if k.endswith("dryrun") else json.loads(s.splitlines()[-1])
            print(k,"OK",flush=True)
        with ZipFile(base/"strategy_v2/results/g11/g11_cpu.zip") as z:z.extractall(temp/"g11")
        invoke(["check.py"],temp/"g11")
        results["g11_cpu"]=dict(exit=0)
        print("g11_cpu OK",flush=True)
        with ZipFile(base/"strategy_v2/results/g10/g10_cpu.zip") as z:z.extractall(temp/"g10")
        invoke(["check.py"],temp/"g10")
        results["g10_cpu"]=dict(exit=0)
        print("g10_cpu OK",flush=True)
        sample=files["strategy_v2/reserve_use.md"].decode("utf8").split("```python\n",1)[1].split("```")[0]
        sample=sample.replace('loop.reset(golden=True)','assert len(car.reports)==3\nloop.reset(golden=True)')
        sample+="\nassert len(car.reports)==0\n"
        invoke(["-c","import sys;sys.path.insert(0,'.')\n"+sample],base)
        results["example"]=dict(exit=0)
        cmd=lambda flags:["-c","import sys,runpy;sys.path.insert(0,'.');sys.argv=['run','--team','white']+"+repr(flags)+";runpy.run_module('strategy_v2.reserve_log',run_name='__main__')"]
        invoke(cmd(["--sample","--out","white.jsonl"]),base)
        invoke(cmd(["--input","white.jsonl","--out","windows.json","--method","exact"]),base)
        r=read(base/"windows.json")
        assert r["observation_only"] and len(r["windows"])==3 and not r["missed"] and not r["stops"]
        results["stream"]=dict(exit=0)
        invoke(["-c","import sys,runpy;sys.path.insert(0,'.');sys.argv=['run','--out','trial.json','--keep','examples_trial'];runpy.run_module('hardware_v3.near_touch_io.dryrun',run_name='__main__')"],base)
        assert read(base/"trial.json")==read(base/"hardware_v3/near_touch_io/synthetic.json")
        results["touch"]=dict(exit=0)
        with ZipFile(base/"hardware_v3/coast_io/coast_cpu.zip") as z:z.extractall(temp/"coast")
        invoke(["verify.py"],temp/"coast")
        results["coast"]=dict(exit=0)
        print("coast OK",flush=True)
        results["all_games"]=json.loads(invoke(["strategy_v2/reserve_check.py"],base))
        print("all games OK",flush=True)
        if not dry:
            archive=OUT/"mini_reserve_lab.zip"
            target.replace(archive)
            manifest=dict(base=digest(old),files=len(files),size=archive.stat().st_size,sha256=digest(archive),tests=results)
            (OUT/"bundle.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),"utf8")
            print(manifest["files"],manifest["size"],manifest["sha256"])
if __name__=="__main__":main("--dry" in sys.argv)
