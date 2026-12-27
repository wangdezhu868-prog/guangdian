"""Separate seal for response heads and all new comparisons. Does not modify the main intervention."""
from strategy_v2.pulse_data import ROOT,digest,read,save
OUT=ROOT/"results/whole294"
F=OUT/"model"
SEAL=OUT/"comparison.json"
def plan():
    train=read(F/"forecast.json")
    trees=read(F/"trees.json")
    assert train["archive"]==trees["archive"]==digest(F/"archive.json")
    assert train["source"]==digest(ROOT/"whole294_net.py")
    assert trees["source"]==digest(ROOT/"whole294_tree.py")
    assert digest(F/"forecast.onnx")==train["onnx"]
    for k,v in trees["models"].items():assert digest(F/("response_"+k+".npz"))==v["sha"]
    for s,_,n in read(OUT/"protocol.json")["sets"].values():assert not set(range(s,s+n))&set(train["boards"])
    return dict(parent=digest(OUT/"protocol.json"),code=digest(ROOT/"whole294_plan.py"),
        weights=digest(F/"forecast.json"),trees=digest(F/"trees.json"),seal=digest(ROOT/"whole294_seal.py"),
        actions=["continue","clear","deliver"],times=[105,111],
        control="Raw read vs prior selective plus prior 105+111 greedy trees. See parent. Same sequence => same branch.",
        secondary="Compare new neural event-mixture response vs direct head using same inputs and backbone on external pairs. Each keeps the original 102 selective. Also compare the equal average with extra trees, updated trees alone, baseline end-stage tree without first, 111 only from read, and baseline first move alone.",
        score="For each alternate control estimate regular utility minus continue minus .15 times the warning difference. Require >.025 and fresh location. Replan only on reached state. Report secondary differences with descriptive 95% clustered intervals. All new options are research-only.",
        prediction="External healthy 10 leaves at selected root. Compare 3s direction and flip, opponent centre displacement >=150mm from continuing in the paired world, relative displacement MAE. For 111 take only the parent reached by the original greedy decision.")
if __name__=="__main__":
    if SEAL.exists():raise FileExistsError(SEAL)
    save(SEAL,plan());print(digest(SEAL))
