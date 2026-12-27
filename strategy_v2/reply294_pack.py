"""Assemble an offline CPU replay and intake package with the previous hardware and detection files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from hashlib import sha256
import re,json,sys,posixpath
from strategy_v2.reserve_pack import checksums,digest,read
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/reply294"
PREV=ROOT/"results/whole294"
NAME="mini294_response_lab.zip"

def assemble(dry=False):
    old=PREV/"mini294_full_lab.zip"
    assert digest(old)==read(PREV/"bundle.json")["sha256"]
    with ZipFile(old) as z:
        files={k:z.read(k) for k in z.namelist()}
    sums=files.pop("SHA256SUMS")
    assert checksums(files)==sums
    check_links=["README.md"]
    def add(p):
        k=p.relative_to(ROOT.parent).as_posix()
        files[k]=p.read_bytes()
        if k=="strategy_v2/results/g15/PORTABLE.md":
            files[k]=files[k].decode().replace("](strategy_v2/","](../../").replace("本包以","请先将 [g15_cpu.zip](g15_cpu.zip) 解压到独立目录。本包以").encode()
        if k=="hardware_v3/heading_io/README.md":
            # Keep vendor sources in their original location only. The offline copy names the directory.
            files[k]=re.sub(r'\[D 版 2023.04.21 原始目录\]\(\.\./\.\./(1\.Mini%20ROS[^)]+)\)',
                lambda m:"D 版 2023.04.21 原始目录（请在原厂资料中查阅 "+m[1].replace("%20"," ")+"，压缩包内未含厂商源码）",files[k].decode()).encode()
        if k.endswith(".md"):check_links.append(k)
    for rel in ("hardware_v3/heading_io","hardware_v3/heading_jig","strategy_v2/results/g15"):
        for f in (ROOT.parent/rel).rglob("*"):
            if f.is_dir() or "__pycache__" in f.parts or f.suffix in {".pyc",".log",".tmp"}:continue
            if f.suffix==".npz" and f.stat().st_size>8000000:continue
            add(f)
    for pat in ("reply294*.py","g15*.py","tests/test_reply294*.py","tests/test_g15*.py"):
        for f in ROOT.glob(pat):add(f)
    for f in [ROOT/"reply294_review.html",OUT/"comparison.json",OUT/"protocol.json",PREV/"bundle.json",
              ROOT/"watch_metric.py",ROOT/"g7_fit.py",ROOT/"g7_options.py",ROOT/"g8_fit.py",ROOT/"whole294_metrics.py",
              ROOT/"reserve_inputs.py",ROOT/"reserve_tree.py",ROOT/"reserve_backward.py",ROOT/"relay_tree.py"]:
        add(f)
    for f in (OUT/"model").iterdir():
        if f.name!="learn.npz" and f.is_file():
            add(f)
            if f.name in ("full.onnx","full.json"):files["models/reply294/"+f.name]=f.read_bytes()
    for f in ("report.json","review.json","review.html","example.npz","cpu.json","tests.txt","sensitivity.json","反应诊断.md","drift.csv","drift.json","bounds.json"):
        add(OUT/f)
    for tag in ("fixed","noise"):
        for f in ("results.json","outcomes.npz","choices.npz","output.npz","manifest.json"):
            add(OUT/tag/f)
    head="# Mini 294 · 对手反应与两步预案\n\n[对抗回放](strategy_v2/results/reply294/review.html) · [航向量具](hardware_v3/heading_jig/README.md) · [独立角速度采集](hardware_v3/heading_io/README.md)\n\n"
    if not dry:
        for f in (ROOT/"reply294_use.md",OUT/"复验报告.md"):add(f)
        for folder in ["duel","flip","draw","worth"]:
            for f in (OUT/folder).rglob("*"):
                if f.is_file() and f.name not in ("supervision.npz","smoke.npz","smoke.json") and f.suffix not in (".log",".pyc"):
                    add(f)
        head+="[结果与限制](strategy_v2/results/reply294/复验报告.md) · [命令与接入](strategy_v2/reply294_use.md) · [金球专项](strategy_v2/results/g15/report.md)\n\n"
    files["README.md"]=head.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    count=0
    for fn in check_links:
        for link in re.findall(r'\]\(([^)]+)\)',files[fn].decode()):
            if '://' in link:continue
            k=posixpath.normpath(posixpath.join(posixpath.dirname(fn),link.strip('<>').split('#')[0]))
            if dry and k.startswith("strategy_v2/results/g15/"):continue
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
            tests[team]=call("reply294_live","sys.argv+=['--team','"+team+"','--sample','--out','trial_"+team+".jsonl'];").strip()
            sample=read(dest/("trial_"+team+".jsonl"))
            assert len(sample["windows"])==3 and sample["missed"]==[] and not sample["stops"]
        tests["cpu"]=json.loads(call("reply294_verify"))
        assert [e["pairs"] for e in tests["cpu"]["tests"]]==[e["pairs"] for e in read(OUT/"cpu.json")["tests"]]
        tests["games"]=json.loads(call("reply294_check"))
        tests["precision"]=call("reply294_sensitivity","sys.argv+=['--check'];").splitlines()[:2]
        if not dry:
            tests["duel"]=json.loads(call("reply294_duel_check"))
            tests["flip"]=json.loads(call("reply294_flip_check"))
            tests["worth"]=json.loads(call("reply294_worth_eval"))
            tests["drift"]=json.loads(call("reply294_drift"))
            tests["bounds"]=json.loads(call("reply294_bounds"))
            for name,script in [("g15_cpu","smoke"),("g15_offline","recount")]:
                with ZipFile(dest/("strategy_v2/results/g15/"+name+".zip")) as z:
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
