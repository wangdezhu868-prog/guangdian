"""Build the portable CPU bundle, validate local navigation and run checks in isolation."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import json,re,sys,posixpath,subprocess
from strategy_v2.end_report import ROOT,read,digest
def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False),'utf8')
from strategy_v2.feint_package import checksums
OUT=ROOT/"results"/"watch"
HOME=ROOT.parent
BASE=ROOT/"results"/"endplan"
def validate(files,paths):
    for path in paths:
        for link in re.findall(r'\]\(([^)]+)\)',files[path].decode("utf8")):
            if '://' in link:continue
            dest=posixpath.normpath(posixpath.join(posixpath.dirname(path),link.strip("<>").split("#")[0]))
            assert dest in files or any(k.startswith(dest+"/") for k in files),(path,dest)
def main(dry):
    old=BASE/"mini_endgame_lab.zip"
    assert digest(old)==read(BASE/"bundle.json")["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    assert files.pop("SHA256SUMS")==checksums(files)
    def add(p):files[p.relative_to(HOME).as_posix()]=p.read_bytes()
    for k in ("watch_live","watch_rule","watch_verify","watch_alt","g7_options","g7_live","g7_intent","g7_watch"):
        add(ROOT/(k+".py"))
    for k in ("gru.onnx","fit.json","sample.npz"):
        files["models/watch/"+k]=(OUT/"model"/k).read_bytes()
    for k in ("effect.onnx","fit.json"):
        files["models/effect/"+k]=(OUT/"effect"/k).read_bytes()
    for k in ("fit_plan.json","verify_plan.json","geometry.json","validation.json",
                "alt/weights.npz","alt/fit.json","alt/plan.json","alt/validation.json","alt/bench.json"):
        add(OUT/k)
    if not dry:
        for k in ("audit.json","review.html","effect/audit.json","alt/confirm.json","pytest.txt","cpu_tests.txt",
                  "cost.json","visibility.json"):
            add(OUT/k)
    for k in ("fit.json","fixture.json","geometry.json","intent.npz","intent_report.json","intent_fit.json",
              "package.json","policy.npz","response.npz","report.json","g7_cpu.zip","review.html","金球G7分支复验.md"):
        add(OUT.parent/"g7"/k)
    for folder in ("gate_sense","edge"):
        for p in (HOME/"hardware_v3"/folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in (".exe",".dll",".pyc",".pyd"):add(p)
    for path in ("LOCALIZATION.md","vision_net/infer.py","tmp/rules_check.txt"):
        add(HOME/path)
    add(next(HOME.glob("*第一轮*7709066092906025232.pdf")))
    add(ROOT/"watch_use.md")
    files["README.md"]=("# Mini 294 mm · 历史估分和对手反应\n\n"
        "先读[本版运行说明](strategy_v2/watch_use.md)。[常规复盘](strategy_v2/results/watch/review.html)和"
        "[金球复盘](strategy_v2/results/g7/review.html)可在浏览器离线打开。以下保留此前版本入口。\n\n").encode("utf8")+files["README.md"]
    validate(files,["hardware_v3/gate_sense/README.md","hardware_v3/edge/README.md","hardware_v3/edge/errors.md",
            "strategy_v2/results/g7/金球G7分支复验.md"]+([] if dry else ["README.md","strategy_v2/watch_use.md"]))
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as td:
        td=Path(td)
        with ZipFile(td/"out.zip","x",ZIP_DEFLATED) as z:
            for name,data in sorted(files.items()):z.writestr(name,data)
        with ZipFile(td/"out.zip") as z:
            assert z.testzip() is None
            assert all(v==z.read(k) for k,v in files.items())
            z.extractall(td/"check")
        results={}
        for name in ("strategy_v2.watch_verify","strategy_v2.end_verify","hardware_v3.verify_stack","rival_vision.verify","hardware_v3.force.dryrun"):
            code=("import sys,runpy;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));"
                  "sys.modules.update({k:None for k in ('torch','warp','ultralytics','mujoco','scipy','sklearn')});"
                  "runpy.run_module('"+name+"',run_name='__main__')")
            r=subprocess.run([sys.executable,"-I","-c",code],cwd=td/"check",capture_output=True,text=True)
            if r.returncode:raise RuntimeError(r.stderr)
            results[name]=json.loads(r.stdout.splitlines()[-1]) if not name.endswith("dryrun") else {"exit":0}
            print(name,"passed",flush=True)
        if dry:return
        package=OUT/"mini_watch_lab.zip"
        (td/"out.zip").replace(package)
        info=dict(base=digest(old),files=len(files),size=package.stat().st_size,sha256=digest(package),tests=results)
        save(OUT/"bundle.json",info)
        print(len(files),info["size"],info["sha256"])
if __name__=="__main__":main("--dry" in sys.argv)
