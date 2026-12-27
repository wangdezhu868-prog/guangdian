"""Assemble an offline CPU replay and intake package with the previous hardware and detection files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from hashlib import sha256
import re,json,sys,posixpath
from strategy_v2.reserve_pack import checksums,digest,read
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/confirm294"
PREV=ROOT/"results/reserve"
NAME="mini294_verified.zip"

def assemble(dry=False):
    old=PREV/"mini_reserve_lab.zip"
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
    for folder in (ROOT.parent/"hardware_v3/mini_intake",ROOT/"results/g11_audit"):
        for f in folder.iterdir():
            if f.is_file() and f.suffix in {".md",".py",".json",".csv"}:add(f)
    for glob in ("reserve_*.py","confirm294*.py","g11*.py"):
        for f in ROOT.glob(glob):add(f)
    for f in (ROOT/"confirm294_review.html",ROOT/"reserve_review.html",ROOT/"Mini294三次决策与终停验证.md",
              PREV/"candidates.json",PREV/"model/back.json",PREV/"model/reserve.onnx",PREV/"model/trained.json",PREV/"back_paths.npz",PREV/"bundle.json",
              ROOT/"results/relay/report.json",OUT/"protocol.json",OUT/"calibration.json",ROOT/"confirm294_use.md"):add(f)
    di="strategy_v2/Mini294三次决策与终停验证.md"
    files[di]=files[di].decode().replace("results/reserve/mini_reserve_lab.zip","../README.md").encode()
    if not dry:
        add(ROOT/"tests/test_confirm294.py")
        for f in ("report.json","review.json","review.html","local.npz","cpu.json","feedback.npz","feedback.json","reliability.json","复验报告.md","tests.txt"):
            add(OUT/f)
        k="strategy_v2/results/confirm294/复验报告.md"
        files[k]=files[k].decode().replace("]("+NAME+")","](../../../README.md)").replace("](bundle.json)","](../../../SHA256SUMS)").encode()
    head="# Mini 294 · 到货检查与双路战术复验\n\n[从这里开始](strategy_v2/confirm294_use.md) · [Mini 到货](hardware_v3/mini_intake/README.md) · [金球分层复核](strategy_v2/results/g11_audit/README.md)\n\n"
    if not dry:head+="[独立复验](strategy_v2/results/confirm294/复验报告.md) · [实况回放](strategy_v2/results/confirm294/review.html)\n\n"
    files["README.md"]=head.encode()+files["README.md"]
    files["SHA256SUMS"]=checksums(files)
    count=0
    for fn in check_links:
        for link in re.findall(r'\]\(([^)]+)\)',files[fn].decode()):
            if '://' in link:continue
            k=posixpath.normpath(posixpath.join(posixpath.dirname(fn),link.strip('<>').split('#')[0]))
            if dry and k.startswith("strategy_v2/results/confirm294/"):continue
            assert k in files or any(j.startswith(k+'/') for j in files),(fn,k)
            count+=1
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/"lab"
        dest.mkdir()
        archive=Path(tmp)/NAME if dry else OUT/NAME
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
        invoke(["-c",bootstrap+"import unittest;unittest.main(module='hardware_v3.mini_intake.test_intake')"])
        tests=dict(intake=True)
        if not dry:
            tests["games"]=json.loads(invoke(["strategy_v2/confirm294_check.py"]))
            tests["cpu"]=json.loads(invoke(["-c",bootstrap+"runpy.run_module('strategy_v2.confirm294_cpu',run_name='__main__')"]))
            assert [e["pairs"] for e in tests["cpu"]]==[e["pairs"] for e in read(OUT/"cpu.json")["tests"]]
        report=dict(base=digest(old),files=len(files),links=count,sha256=digest(archive),bytes=archive.stat().st_size,tests=tests)
        print(len(files),count,report["bytes"],report["sha256"])
        if not dry:(OUT/"bundle.json").write_text(json.dumps(report,indent=2),"utf8")
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--dry"])
    assemble(bool(sys.argv[1:]))
