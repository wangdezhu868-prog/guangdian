"""Combine previously verified CPU kits with new replay, paired audit and CAD. Full G19 replay archives included."""
import json,re,sys,posixpath
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from strategy_v2.reserve_pack import digest,checksums,read,ROOT
OUT=ROOT/"results/g19"
PREV=ROOT/"results/fuse294"
NAME="mini294_feedback_lab.zip"
def package(dry=False):
    base=PREV/"mini294_fusion_lab.zip"
    assert digest(base)==read(PREV/"bundle.json")["sha256"]
    with ZipFile(base) as z:files={k:z.read(k) for k in z.namelist()}
    sums=files.pop("SHA256SUMS")
    assert sums==checksums(files)
    links=["README.md"]
    def add(p):
        key=p.relative_to(ROOT.parent).as_posix()
        files[key]=p.read_bytes()
        if key.endswith(".md"):
            if key=="strategy_v2/results/g18/PORTABLE.md":
                files[key]=files[key].decode().replace("](strategy_v2/","](../../").encode()
            links.append(key)
    for k in ("g19","finish294"):
        for pat in [k+"*.py","tests/test_"+k+"*.py",k+"*.html",k+"*.md"]:
            for p in ROOT.glob(pat):add(p)
    add(PREV/"bundle.json")
    for folder in ("hardware_v3/brake_fit","strategy_v2/results/g19","strategy_v2/results/finish294"):
        for p in (ROOT.parent/folder).rglob("*"):
            if p.is_dir() or "__pycache__" in p.parts or any(t.startswith("tmp") for t in p.parts):continue
            if p.name in ("bundle.json",NAME,NAME+".sha256") or p.suffix in (".pyc",".log",".tmp"):continue
            if dry and "deployment" in p.parts:continue
            add(p)
    hist=OUT.parent/"g18"
    plan=read(hist/"plan.json")
    from strategy_v2.g18_live import WEIGHTS
    for k in WEIGHTS:add(OUT.parent/k)
    add(OUT.parent/"g11/fit.json")
    for k in [*plan["source"],*read(hist/"training.json")["files"],"watch_metric","g7_data","g7_live","g8_data","stable294_gold_eval"]:
        add(ROOT/(k+".py"))
    for key in [*plan["ppo_sources"],*plan["geometry"]["sources"]]:add(ROOT.parent/key)
    for tag in ("fixed","noise"):
        for dr in (hist,OUT.parent/"fuse294_gold"):
            for ext in (".json",".npz"):add(dr/(tag+"_g18"+ext))
    for p in (hist/"predictions.npz",OUT.parent/"stable294/fixed_gold.json"):add(p)
    intro="# Mini 294 · 金球变向与 36 秒整场对抗\n\n[本轮报告](strategy_v2/results/g19/复验报告.md) · [同局九路对照](strategy_v2/results/g19/review.html) · [预警勘误](strategy_v2/results/g19/risk.md) · [金球单车](strategy_v2/results/g19/PORTABLE.md) · [CART36 单车](strategy_v2/results/finish294/单车接入.md) · [整场结果](strategy_v2/results/finish294/deployment/review.md) · [横移与制动台架](hardware_v3/brake_fit/README.md)\n\n"
    files["README.md"]=intro.encode()+files["README.md"]
    if dry:files={k:v for k,v in files.items() if (not k.endswith(".zip") or k.endswith("g19_cpu.zip"))}
    files["SHA256SUMS"]=checksums(files)
    missing=[];total=0
    for src in links:
        for uri in re.findall(r'\]\(([^)]+)\)',files[src].decode()):
            if "://" in uri:continue
            key=posixpath.normpath(posixpath.join(posixpath.dirname(src),uri.strip("<>").split("#")[0]))
            if key not in files and not any(k.startswith(key+"/") for k in files):missing.append((src,key))
            total+=1
    print("links",total,"missing",missing[:20],flush=True)
    if not dry and missing:raise ValueError(missing)
    with TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)/"lab";zip_path=Path(tmp)/NAME
        with ZipFile(zip_path,"x",ZIP_DEFLATED,compresslevel=2) as z:
            for k,v in sorted(files.items()):z.writestr(k,v,compress_type=0 if k.endswith((".npz",".zip",".3mf")) else ZIP_DEFLATED)
        with ZipFile(zip_path) as z:
            assert z.testzip() is None and len(z.namelist())==len(files)
            z.extractall(dest)
        for h in (dest/"SHA256SUMS").read_text("utf8").splitlines():
            sha,k=h.split(maxsplit=1)
            assert sha==digest(dest/k)
        def call(module,args=None):
            bootstrap=("import sys,runpy;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));"
                "sys.modules.update({k:None for k in ('torch','warp','scipy','sklearn','cv2','mujoco','mujoco_warp')});"
                "sys.argv=['run']+"+repr(args or [])+";runpy.run_module('strategy_v2."+module+"',run_name='__main__')")
            print("isolated",module,flush=True)
            q=run([sys.executable,"-I","-B","-X","utf8","-c",bootstrap],cwd=dest,capture_output=True)
            if q.returncode:raise RuntimeError((q.stdout+q.stderr).decode("utf8","replace")[-2000:])
            return q.stdout.decode().strip()
        tests={}
        for k,args in (("g19_check",[]),("g19_risk",["--check"]),("g19_diagnostic",[]),("g19_influence",[]),
                       ("g19_data",[]),("g19_recount",["fixed","noise"]),("g19_cases",[])):
            tests[k]=call(k,args)[-1100:]
        if not dry:
            tests["finish294"]=call("finish294_recheck",["verify"])
            tests["displacement"]=call("g19_displacement",[])
            tests["cart36"]=call("finish294_car_check",[])
            tests["rotation"]=call("finish294_rotation",[])
            tests["extra"]=call("finish294_extra",[])
            with ZipFile(dest/"strategy_v2/results/finish294/mini294_cart36.zip") as z:assert not z.testzip()
            q=run([sys.executable,"-B","-m","unittest","hardware_v3.brake_fit.test_brake_fit","hardware_v3.brake_fit.test_reversal","strategy_v2.tests.test_g19"],cwd=dest,capture_output=True)
            if q.returncode:raise RuntimeError((q.stdout+q.stderr).decode("utf8","replace")[-2000:])
            tests["unittest"]=q.stderr.decode("utf8","replace")
        with ZipFile(dest/"strategy_v2/results/g19/g19_cpu.zip") as z:assert not z.testzip()
        desc=dict(base=digest(base),files=len(files),links=total,sha256=digest(zip_path),
                  bytes=zip_path.stat().st_size,tests=tests)
        print(desc["files"],total,desc["bytes"],desc["sha256"])
        if not dry:
            if (OUT/NAME).exists():raise FileExistsError(NAME)
            zip_path.replace(OUT/NAME)
            (OUT/"bundle.json").write_text(json.dumps(desc,indent=2),"utf8")
            (OUT/(NAME+".sha256")).write_text(desc["sha256"]+"  "+NAME+"\n","ascii")
if __name__=="__main__":package("--dry" in sys.argv)
