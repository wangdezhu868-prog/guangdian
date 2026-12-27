"""Assemble an offline CPU replay and intake package with the previous hardware and detection files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from hashlib import sha256
import re,json,sys,posixpath
from strategy_v2.reserve_pack import checksums,digest,read
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/whole294"
PREV=ROOT/"results/confirm294"
NAME="mini294_full_lab.zip"

def assemble(dry=False):
    old=PREV/"mini294_verified.zip"
    assert digest(old)==read(PREV/"bundle.json")["sha256"]
    with ZipFile(old) as z:
        files={k:z.read(k) for k in z.namelist()}
    sums=files.pop("SHA256SUMS")
    assert checksums(files)==sums
    check_links=["README.md"]
    def add(p):
        k=p.relative_to(ROOT.parent).as_posix()
        files[k]=p.read_bytes()
        if k.endswith(".md"):check_links.append(k)
    for rel in ("hardware_v3/gap100","hardware_v3/gap100_io","hardware_v3/gap100_cal",
                "strategy_v2/results/g12","strategy_v2/results/g13","strategy_v2/results/g14"):
        for f in (ROOT.parent/rel).rglob("*"):
            if f.is_dir() or "__pycache__" in f.parts or f.suffix in {".pyc",".log",".tmp"}:continue
            if f.name=="input.npz" or ("g14" not in f.parts and "results" in f.parts and f.suffix==".npz" and f.stat().st_size>1000000):continue
            add(f)
    for pat in ("whole294*.py","g12*.py","g13*.py","tests/test_whole294*.py","g14*.py","tests/test_g14*.py"):
        for f in ROOT.glob(pat):add(f)
    for f in [ROOT/"whole294_review.html",ROOT/"whole294_stream.md",ROOT.parent/"vision/tracking.py",
              ROOT.parent/"vision/detect.py",ROOT/"whole294_use.md",OUT/"comparison.json",OUT/"protocol.json",
              ROOT/"watch_metric.py",ROOT/"g14_review.html",ROOT/"g14_portable.md",PREV/"bundle.json"]:
        add(f)
    for name in ("archive.json","forecast.onnx","forecast.json","trees.json","response_mid.npz","response_late.npz","example.npz"):
        f=OUT/"model"/name
        add(f)
        if name not in {"archive.json","example.npz"}:files["models/whole294/"+name]=f.read_bytes()
    head="# Mini 294 · 三次决策对抗与金球实测准备\n\n[从这里开始](strategy_v2/whole294_use.md) · [接入传感器](strategy_v2/whole294_stream.md) · [实物清单](hardware_v3/gap100_io/bench.md)\n\n"
    if not dry:
        for f in ("report.json","review.json","review.html","local.npz","cpu.json","tests.txt","study.json","reaction.json","reaction.npz","全场复验报告.md"):add(OUT/f)
        for tag in ("standard","random"):
            for f in ("results.json","outcomes.npz","policies.npz","output.npz","manifest.json"):
                add(OUT/tag/f)
        head+="[全场复验](strategy_v2/results/whole294/全场复验报告.md) · [两分钟回放](strategy_v2/results/whole294/review.html) · [金球首轮](strategy_v2/results/g12/README.md) · [金球解围](strategy_v2/results/g13/README.md)\n\n"
    files["README.md"]=head.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    count=0
    for fn in check_links:
        for link in re.findall(r'\]\(([^)]+)\)',files[fn].decode()):
            if '://' in link:continue
            k=posixpath.normpath(posixpath.join(posixpath.dirname(fn),link.strip('<>').split('#')[0]))
            if dry and (k.startswith("strategy_v2/results/whole294/") or k.startswith("hardware_v3/gap100_cal/") or k.startswith("strategy_v2/results/g13/") or k.startswith("strategy_v2/results/g14/")):continue
            assert k in files or any(j.startswith(k+'/') for j in files),(fn,k)
            count+=1
    with TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"lab"
        dest.mkdir()
        archive=Path(tmp)/NAME
        with ZipFile(archive,"x",ZIP_DEFLATED,compresslevel=2) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
        with ZipFile(archive) as z:
            assert len(files)==len(z.namelist()) and z.testzip() is None
            z.extractall(dest)
        for line in (dest/"SHA256SUMS").read_text("utf8").splitlines():
            h,k=line.split(maxsplit=1)
            assert digest(dest/k)==h
        def invoke(cmd):
            r=run([sys.executable,"-I","-B",*cmd],cwd=dest,capture_output=True)
            if r.returncode:raise RuntimeError((r.stdout+r.stderr).decode("utf8","replace")[-1000:])
            return r.stdout.decode("utf8","replace")
        bootstrap=("import sys,runpy;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));"
               "sys.modules.update({k:None for k in ('torch','warp','scipy','ultralytics','sklearn','mujoco')});sys.argv=['run'];")
        def call(module,suffix=""):
            return invoke(["-c",bootstrap+suffix+"runpy.run_module('strategy_v2."+module+"',run_name='__main__')"])
        tests=dict()
        for team in ("red","white"):
            tests[team]=call("whole294_live","sys.argv+=['--team','"+team+"','--sample','--out','trial_"+team+".jsonl'];").strip()
            sample=read(dest/("trial_"+team+".jsonl"))
            assert len(sample["windows"])==3 and sample["missed"]==[] and not sample["stops"]
        if not dry:
            tests["games"]=json.loads(invoke(["strategy_v2/whole294_check.py"]))
            tests["cpu"]=json.loads(call("whole294_verify"))
            assert [e["pairs"] for e in tests["cpu"]["tests"]]==[e["pairs"] for e in read(OUT/"cpu.json")["tests"]]
            tests["study"]=json.loads(call("whole294_study"))
            tests["reaction"]=json.loads(call("whole294_reaction"))
            tests["gold"]=call("g14_eval","sys.argv+=['--verify'];").strip()
        report=dict(base=digest(old),files=len(files),links=count,sha256=digest(archive),bytes=archive.stat().st_size,tests=tests)
        print(len(files),count,report["bytes"],report["sha256"])
        if not dry:
            archive.replace(OUT/NAME)
            (OUT/"bundle.json").write_text(json.dumps(report,indent=2),"utf8")
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--dry"])
    assemble(bool(sys.argv[1:]))
