"""Build a portable no-actuator archive with hashes and isolated test runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import json,sys,subprocess
from strategy_v2.end_report import OUT,MODEL,digest,read,ROOT
from strategy_v2.feint_package import checksums

HOME=ROOT.parent
BASE=OUT.parent/"adapt"
def build(dry=False):
    old=BASE/"mini_mec_d54_lab.zip"
    assert digest(old)==read(BASE/"bundle.json")["sha256"]
    with ZipFile(old) as z:files={k:z.read(k) for k in z.namelist()}
    assert files.pop("SHA256SUMS")==checksums(files)
    def add(p):files[p.relative_to(HOME).as_posix()]=p.read_bytes()
    for k in ("end_verify.py","end_live.py","end_actions.py","end_trigger.py","release_live.py","end_alt_live.py",
              "g6_live.py","g6_route.py","arena_v2.py","goal_audit.py","end_use.md"):add(ROOT/k)
    for k in ("warp_match.py","gpu_physics.py","device_arena.py"):add(HOME/"win_lab"/k)
    add(HOME/"game"/"match.py")
    for p in (HOME/"hardware_v3").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in (".exe",".dll",".pyc",".pyd"):
            add(p)
    for k in ("fit.json","first.onnx","second.onnx"):files["models/endplan/"+k]=(MODEL/k).read_bytes()
    for k in ("plan.json","audit.json","review.html","test.json","release_plan.json","alt/ridge.npz","alt/export.json","alt/report.json"):
        add(OUT/k)
    for k in ("impact.json","closed.json","release.json","confidence.json","break_even.json"):
        if not dry or (OUT/k).exists():add(OUT/k)
    for k in ("gru.npz","fixture.json","g6_cpu.zip","trial/audit.json","trial/transfer.json","report.json","package.json"):
        add(OUT.parent/"g6"/k)
    assert dry or (HOME/"hardware_v3"/"contact_fit"/"README.md").exists()
    files["README.md"]=("# Mini 麦轮推棋车 · 终局联调\n\n请先看[本版说明和示例](strategy_v2/end_use.md)、"
            "[终局九分支复盘](strategy_v2/results/endplan/review.html)、[测力台架](hardware_v3/contact/README.md)。"
            "目录中的使用说明.md 是上版 D54 联调流程。保留原 read 和金球 PPO。\n\n").encode("utf8")+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    checks={}
    with TemporaryDirectory(dir=OUT) as tmp:
        base=Path(tmp)
        with ZipFile(base/"lab.zip","x",ZIP_DEFLATED) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
        with ZipFile(base/"lab.zip") as z:
            assert z.testzip() is None
            z.extractall(base/"check")
        for name in ("strategy_v2.end_verify","strategy_v2.adapt_verify","hardware_v3.verify_stack",
                     "rival_vision.verify","hardware_v3.force.dryrun"):
            prefix=("import sys,runpy; from pathlib import Path; sys.path.insert(0,str(Path.cwd()));"
                  "sys.modules.update({i:None for i in ['torch','warp','ultralytics','mujoco','sklearn','scipy']});")
            code=prefix+"runpy.run_module('"+name+"',run_name='__main__')"
            p=subprocess.run([sys.executable,"-I","-c",code],cwd=base/"check",capture_output=True,text=True)
            if p.returncode:raise RuntimeError(p.stderr)
            if name.endswith("dryrun"):checks[name]=dict(exit=p.returncode,stdout_length=len(p.stdout))
            else:checks[name]=json.loads(p.stdout.splitlines()[-1])
            print(name,"OK",flush=True)
        if dry:return
        dest=OUT/"mini_endgame_lab.zip"
        (base/"lab.zip").replace(dest)
        manifest=dict(files=len(files),size=dest.stat().st_size,sha256=digest(dest),tests=checks)
        (OUT/"bundle.json").write_text(json.dumps(manifest,indent=2),"utf8")
        print(len(files),manifest["size"],manifest["sha256"])

if __name__=="__main__":build("--dry" in sys.argv)
