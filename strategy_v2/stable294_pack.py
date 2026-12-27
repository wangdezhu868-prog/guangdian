"""Assemble an offline CPU replay and intake package with the previous hardware and detection files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from hashlib import sha256
import re,json,sys,posixpath
from strategy_v2.reserve_pack import checksums,digest,read
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/stable294"
PREV=ROOT/"results/reply294"
NAME="mini294_stable_lab.zip"

def assemble(dry=False):
    old=PREV/"mini294_response_lab.zip"
    assert digest(old)==read(PREV/"bundle.json")["sha256"]
    with ZipFile(old) as z:
        files={k:z.read(k) for k in z.namelist()}
    sums=files.pop("SHA256SUMS")
    assert checksums(files)==sums
    check_links=["README.md"]
    def add(p):
        k=p.relative_to(ROOT.parent).as_posix()
        files[k]=p.read_bytes()
        if k in ("strategy_v2/results/g16/PORTABLE.md","strategy_v2/results/g17/PORTABLE.md"):
            files[k]=files[k].decode().replace("](strategy_v2/","](../../").replace("解压本包","解压对应单车子包").encode()
        if k.endswith(".md"):check_links.append(k)
    for folder in ("hardware_v3/push_fit","hardware_v3/far_gate","strategy_v2/results/g16","strategy_v2/results/both294","strategy_v2/results/g17"):
        for f in (ROOT.parent/folder).rglob("*"):
            if f.is_dir() or "__pycache__" in f.parts or f.suffix in {".pyc",".log",".tmp"}:continue
            if f.suffix==".npz" and f.stat().st_size>8000000:continue
            if f.name=="oof.npz":continue
            add(f)
    # CPU packages include fixed evaluation records only.
    if not dry:
        for p in (ROOT/"results/stable294_gold").iterdir():
            if p.is_file() and p.suffix in (".json",".md",".csv",".zip",".html"):add(p)
    for p in (ROOT/"mini_kernels.py",ROOT/"reserve_data.py",ROOT.parent/"vision_net/data.py",
              ROOT.parent/"vision/build_templates.py",ROOT.parent/"vision/detect.py",ROOT.parent/"vision/glyphs.npz",
              ROOT.parent/"vision_net/infer.py",ROOT.parent/"vision_net/xiangqi11n.onnx"):
        add(p)
    for pat in ("stable294*.*","both294*.py","g16*.py","g17*.py","tests/test_both294*.py","tests/test_stable294*.py","tests/test_g16*.py","tests/test_g17*.py"):
        for f in ROOT.glob(pat):
            if f.is_file() and f.suffix in (".py",".md",".html"):add(f)
    for f in [PREV/"bundle.json",ROOT/"watch_metric.py",ROOT/"g10_lane.py",ROOT/"g11_policy.py",ROOT/"strategy_trials.py",ROOT/"closing.py",ROOT/"g13_policy.py",ROOT/"hysteresis_switcher.py",ROOT/"pulse_data.py",ROOT/"reserve_tree.py",
              ROOT/"reserve_backward.py",ROOT/"reserve_inputs.py",ROOT/"whole294_eval.py",ROOT/"reply294_duel_check.py"]:add(f)
    for f in OUT.rglob("*"):
        if f.is_dir() or f.name in ("bundle.json",NAME,"data.npz","fit.npz","training.npz","welfare.json","smoke.npz"):continue
        if f.suffix in (".npz",".npy",".onnx",".json",".txt",".csv",".md",".html") and len(f.relative_to(OUT).parts)<=2:
            add(f)
            if f.name in ("history.onnx","history.json"):files["models/stable294/"+f.name]=f.read_bytes()
    head="# Mini 294 · 对手原意、改向与守门\n\n[使用说明](strategy_v2/stable294_use.md) · [全程路线预测](strategy_v2/results/stable294/routes/tracker.html) · [原图识别台架](hardware_v3/far_gate/VISION.md) · [金球 G16](strategy_v2/results/g16/review.html) · [斜推台架](hardware_v3/push_fit/README.md)\n\n"
    if not dry:
        head+="[综合报告](strategy_v2/results/stable294/复验报告.md) · [常规赛回放](strategy_v2/results/stable294/review.html) · [金球 G17](strategy_v2/results/g17/review.html) · [同一局面对调控制器](strategy_v2/results/stable294/swap/match_audit.json)\n\n"
    files["README.md"]=head.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    count=0
    for fn in check_links:
        for link in re.findall(r'\]\(([^)]+)\)',files[fn].decode()):
            if '://' in link:continue
            k=posixpath.normpath(posixpath.join(posixpath.dirname(fn),link.strip('<>').split('#')[0]))
            if dry and k.startswith(("strategy_v2/results/stable294_gold/","strategy_v2/results/g17/","strategy_v2/results/stable294/")):continue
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
            tests[team]=call("stable294_observe","sys.argv+=['--team','"+team+"','--sample','--out','trial_"+team+".jsonl'];").strip()
            sample=read(dest/("trial_"+team+".jsonl"))
            assert len(sample["route_forecasts"])==161 and sample["disabled"] is None
            assert all(w["opponent_gate"]["estimate_only"] for w in sample["windows"][1:])
            assert len(sample["windows"])==3 and sample["missed"]==[] and not sample["stops"]
        tests["bench"]=invoke(["-c",bootstrap+"from hardware_v3.far_gate.compare import YoloDetector,TemplateBank; print(YoloDetector().size,len(TemplateBank().matrices))"])
        if dry:
            if (OUT/"routes/net.json").exists():tests["routes"]=json.loads(call("stable294_routes"))
            tests["dev"]=json.loads(call("stable294_verify","sys.argv.append('--development');"))
        else:
            tests["cpu"]=json.loads(call("stable294_verify"))
            assert [e["pairs"] for e in tests["cpu"]["tests"]]==[e["pairs"] for e in read(OUT/"cpu.json")["tests"]]
            tests["games"]=json.loads(call("stable294_check"))
            tests["swap"]=call("stable294_swap_check")
            tests["tactics"]=call("stable294_tactics")
            tests["routes"]=json.loads(call("stable294_routes"))
            tests["forecast"]=call("stable294_routes_eval","sys.argv.append('--check');")
            tests["far"]=call("stable294_far","sys.argv.append('--check');")
            tests["sight"]=call("stable294_sight","sys.argv.append('--check');")
            tests["stress"]=call("stable294_stress")
            with ZipFile(dest/"strategy_v2/results/stable294_gold/stable294_gold.zip") as z:
                assert z.testzip() is None
                z.extractall(dest/"gold_verify")
            tests["gold_recount"]=invoke(["gold_verify/recount.py"])[-300:]
            tests["capacity"]=call("stable294_capacity","sys.argv+=['--recount','strategy_v2/results/stable294/capacity.npz','--json'];")[-400:]
        for name,script in [("g16_cpu","smoke"),("g16_offline","recount"),("g17_offline","recount"),("g17_cpu","smoke")]:
            archive2=dest/("strategy_v2/results/"+name[:3]+"/"+name+".zip")
            if dry and not archive2.exists():continue
            with ZipFile(archive2) as z:
                assert z.testzip() is None
                z.extractall(dest/name)
            tests[name]=invoke([name+"/"+script+".py"])[-400:]
        report=dict(base=digest(old),files=len(files),links=count,sha256=digest(archive),bytes=archive.stat().st_size,tests=tests)
        print(len(files),count,report["bytes"],report["sha256"])
        if not dry:
            archive.replace(OUT/NAME)
            (OUT/"bundle.json").write_text(json.dumps(report,indent=2),"utf8")
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--dry"])
    assemble(bool(sys.argv[1:]))
