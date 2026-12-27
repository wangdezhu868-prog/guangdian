"""Loss of each independent field measurement. CPU only, no motion output."""
import json,shutil
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from pathlib import Path
from strategy_v2.pulse_data import ROOT,digest,read
from strategy_v2.reserve_log import controller,replay,sample
def case(folder):
    out={}
    for team in ("red","white"):
        car=controller(folder,team)
        for drop in (None,"radar","camera","pose"):
            z=replay(car,sample(team,drop))
            brief=dict(missed=z["missed"],windows=[v["t"] for v in z["windows"]],stops=z["stops"])
            out[team+"_"+str(drop)]=brief
            if drop:
                assert z["missed"]==[105,111] and z["stops"] and all(s[1]==drop+"_timeout" for s in z["stops"])
            else:assert not z["missed"] and not z["stops"]
    return out
def run():
    d=ROOT.parent/"models"
    if (d/"reserve/reserve.onnx").is_file():return case(d)
    r=ROOT/"results/relay"
    path=r/"mini_relay_lab.zip"
    assert digest(path)==read(r/"bundle.json")["sha256"]
    with TemporaryDirectory() as td,ZipFile(path) as z:
        for k in z.namelist():
            if k.startswith("models/") and k.endswith((".json",".onnx",".npz")):z.extract(k,td)
        d=Path(td)/"models"
        shutil.copytree(ROOT/"results/reserve/model",d/"reserve")
        return case(d)
if __name__=="__main__":
    result=run()
    reference=ROOT/"results/reserve/stream.json"
    if reference.is_file():assert read(reference)==result
    print(json.dumps(result))
