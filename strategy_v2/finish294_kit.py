"""Self-contained shadow kit using existing Pilot sensor stack and the frozen CART."""
from subprocess import run
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from strategy_v2.reserve_pack import ROOT,digest,checksums,read
from pathlib import Path
import sys,json
OUT=ROOT/"results/finish294"
def main():
    with ZipFile(OUT.parent/"fuse294/mini294_pilot.zip") as z:
        files={k:z.read(k) for k in z.namelist()}
    assert files.pop("SHA256SUMS")==checksums(files)
    files.pop("g18_cpu.zip",None)
    files["README.md"]=(OUT/"单车接入.md").read_bytes()
    for name in ("finish294.py","finish294_car.py","finish294_car_check.py","early294_fit.py","early294_trial.py",
                 "results/early294/value.npz","results/early294/response.npz"):
        files["strategy_v2/"+name]=(ROOT/name).read_bytes()
    for name in ("model.json","cart.npz","car.json","car_samples.npz","deployment/review.md"):
        files["strategy_v2/results/finish294/"+name]=(OUT/name).read_bytes()
    files["SHA256SUMS"]=checksums(files)
    with TemporaryDirectory(dir=OUT) as tmp:
        root=Path(tmp)
        file=root/"mini294_cart36.zip"
        with ZipFile(file,"x",ZIP_DEFLATED,compresslevel=3) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
        with ZipFile(file) as z:
            assert z.testzip() is None
            z.extractall(root)
        def check(mod,args):
            code=("import sys,runpy;sys.path.insert(0,'.');sys.modules.update({k:None for k in ('torch','warp','mujoco','sklearn','cv2','scipy')});"
                 "sys.argv=['check']+"+repr(args)+";runpy.run_module('strategy_v2."+mod+"',run_name='__main__')")
            run([sys.executable,"-I","-B","-c",code],cwd=root,check=True)
        check("finish294_car_check",[])
        for team in ("red","white"):
            check("finish294_car",["--team",team,"--sample","--out",team+".jsonl"])
            d=read(root/(team+".jsonl"))
            assert len(d["cart36"])==len(d["windows"])==3 and not d["missed"] and not d["stops"] and not d["disabled"]
            assert len({r["controller"] for r in d["cart36"]})==1
        result=dict(bytes=file.stat().st_size,sha256=digest(file),files=len(files))
        print(result)
        if (OUT/file.name).exists():raise FileExistsError(file.name)
        file.replace(OUT/file.name)
        (OUT/"car_bundle.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        (OUT/(file.name+".sha256")).write_text(result["sha256"]+"  "+file.name+"\n","ascii")
if __name__=="__main__":main()
