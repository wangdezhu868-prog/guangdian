"""Combine previously verified CPU kits with new replay, paired audit and CAD. Raw training and simulator files stay local."""
import json,re,sys,posixpath
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from subprocess import run
from strategy_v2.reserve_pack import digest,checksums,read,ROOT
OUT=ROOT/"results/fuse294"
PREV=ROOT/"results/stable294"
NAME="mini294_fusion_lab.zip"
def package(dry=False):
    base=PREV/"mini294_stable_lab.zip"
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
    for k in ("fuse294","anticipate294","early294","shift294","pilot294","g18","duel294","bank294","path294"):
        for pat in [k+"*.py","tests/test_"+k+"*.py",k+"*.html",k+"*.md"]:
            for p in ROOT.glob(pat):add(p)
    add(PREV/"bundle.json")
    for folder in ("hardware_v3/hq_mount","hardware_v3/dual_gate","strategy_v2/results/g18",
                   "strategy_v2/results/early294","strategy_v2/results/anticipate294","strategy_v2/results/shift294",
                   "strategy_v2/results/fuse294","strategy_v2/results/fuse294_gold",
                   "strategy_v2/results/duel294","strategy_v2/results/bank294"):
        for p in (ROOT.parent/folder).rglob("*"):
            if p.is_dir() or "__pycache__" in p.parts or p.name.startswith(("screen","tmp")):continue
            if p.name in ("data.npz","fit.npz","play.npz","preview.html","path_preview.html","train.npz","bundle.json",NAME,NAME+".sha256"):continue
            if p.suffix in (".pyc",".log",".tmp"):continue
            if p.suffix==".npz" and p.stat().st_size>8000000 and p!=OUT/"sample.npz":continue
            if p.name=="fixture.npz" and (not dry or p.parent.name!="fixed"):continue
            add(p)
    assert "strategy_v2/results/fuse294/sample.npz" in files
    intro="# Mini 294 · 诱离、回防与整场对照\n\n[本轮报告](strategy_v2/results/fuse294/复验报告.md) · [单车接入](strategy_v2/fuse294_use.md) · [整场复盘](strategy_v2/results/fuse294/paths.html) · [末段复盘](strategy_v2/results/fuse294/review.html) · [对门镜头架](hardware_v3/hq_mount/MINI.md)\n\n"
    files["README.md"]=intro.encode()+files["README.md"]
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
            for k,v in sorted(files.items()):z.writestr(k,v)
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
            q=run([sys.executable,"-I","-B","-c",bootstrap],cwd=dest,capture_output=True)
            if q.returncode:raise RuntimeError((q.stdout+q.stderr).decode("utf8","replace")[-2000:])
            return q.stdout.decode().strip()
        tests={}
        for team in ("red","white"):
            tests[team]=call("fuse294_live" if dry else "pilot294",["--team",team,"--sample","--out",team+".jsonl"])
            t=read(dest/(team+".jsonl"))
            assert len(t["windows"])==3 and not t["stops"] and not t["missed"]
            if not dry:assert len(t["early"])==3 and all(v["status"]=="ok" for v in t["early"])
        tests["audit"]=json.loads(call("fuse294_audit"))
        if not dry:
            tests["end"]=json.loads(call("fuse294_verify"))
            tests["pilot"]=json.loads(call("pilot294_check"))
            tests["duel"]=call("duel294_live")
            tests["path"]=call("path294_check",["--data"])
            tests["entry"]=call("path294_entry")
            tests["contact"]=call("fuse294_contact",["check"])
            tests["veto"]=call("fuse294_veto_eval",["--replay"])
            for f in ("strategy_v2/results/g18/g18_cpu.zip","strategy_v2/results/g18/g18_recount.zip",
                      "strategy_v2/results/fuse294/mini294_pilot.zip"):
                with ZipFile(dest/f) as z:assert not z.testzip()
        desc=dict(base=digest(base),files=len(files),links=total,sha256=digest(zip_path),
                  bytes=zip_path.stat().st_size,tests=tests)
        print(desc["files"],total,desc["bytes"],desc["sha256"])
        if not dry:
            if (OUT/NAME).exists():raise FileExistsError(NAME)
            zip_path.replace(OUT/NAME)
            (OUT/"bundle.json").write_text(json.dumps(desc,indent=2),"utf8")
            (OUT/(NAME+".sha256")).write_text(desc["sha256"]+"  "+NAME+"\n","ascii")
if __name__=="__main__":package("--dry" in sys.argv)
