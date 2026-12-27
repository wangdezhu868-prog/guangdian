"""Board and source registry. Keep training separate from full held-out play."""
from pathlib import Path
import sys,os,subprocess
import numpy as np
from strategy_v2.g18_data import read,put,sha,check,join
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/g20"
PLAN=OUT/"schedule.json"
TEST=OUT/"sealed.json"
TIMES=(24,32)
ARMS=tuple(str(a)+str(b) for a in range(3) for b in range(3))+("again",)
CONTROL=("ppo","pointer","plain","forest","repeat")
TAGS=("fixed","noise")
ROLES=("ppo","br2","br3","raid")
SETS=dict(fit=(62010000,62020000,64),hold=(62030000,62040000,96))
def protocol():
    code=["g20_run","g20_gpu","g20_proof","g19_gpu","g7_options","g5_option","stable294_guarded",
          "stable294_capacity","strategy_trials","mini_geometry","mini_kernels","arena_v2","belief","skills","closing"]
    src=read(OUT.parent/"g18/plan.json")
    for file,h in src["ppo_sources"].items():check(sha(ROOT.parent/file)==h,file)
    return dict(code={k:sha(ROOT/(k+".py")) for k in code},models=src["ppo_sources"],
        sets={k:list(v) for k,v in SETS.items()},roles=list(ROLES),timeline=list(TIMES),arms=list(ARMS),controls=list(CONTROL),
        design="PPO throughout, no G18 selector. At 3.6 and 4.8 s consider continue, constrained speed cap or lateral release (G19). Use own camera history only. Do not alter opponent. Original referee, clock, and previous MPC/PPO executor.",
        labels="Opposing active commitment's anchor is the unique source disk of the track's last exact detection at commit. Retain until actual recommit. Ambiguous, no targeted piece, and ended must stay distinct. No true identity as policy input. Training only uses counterfactual labels from different arms.",
        schedule="Nine full commands plus one rotating replay on training boards. Both teams. Four opponent roles. Fixed and randomized. Repeat pointer exactly on holdout. All arms share starts. Do not discard passes. Exclude the matched set on invalid world, report count. Require exact replay for promotion.",
        metrics="Primary pointer vs PPO full gold wins, stratified board bootstrap 16384, 95% interval lower > 0, no increase in own alert games, improvement both domains and sides, identical replay. Forest and plain comparisons descriptive. Joint score, alert and rival goal predictions without privileged inputs.")
def lock():
    check(read(PLAN)==protocol(),"source lock changed")
    return sha(PLAN)
def rows(stage,tag):
    start=SETS[stage][TAGS.index(tag)]
    m=SETS[stage][-1];ii=np.arange(8*m)
    return dict(board=start+ii//2%m,side=ii%2,role=ii//(m*2))
def request(key,layout):
    n=len(layout["side"])
    if key=="again":a=np.unique(layout["board"],return_inverse=True)[1]%9
    elif key in ARMS:a=np.full(n,int(key[0])*3+int(key[1]))
    else:a=np.zeros(n,int)
    return np.column_stack((a//3,a%3)).astype("i1")
def file(stage,tag,key):return OUT/stage/tag/(key+".npz")
def load(stage,tag,key):
    path=file(stage,tag,key);meta=read(path.with_suffix(".json"))
    check(meta["raw"]==sha(path) and meta["setup"]==sha(PLAN),"raw integrity")
    if stage=="hold":check(meta["seal"]==sha(TEST),"test seal")
    with np.load(path) as z:return dict(z)
def main(task):
    OUT.mkdir(exist_ok=True,parents=True)
    if task=="lock":put(PLAN,protocol());print("locked",lock());return
    if task!="probe":lock()
    assert task in (*SETS,"probe")
    for tag in TAGS[:1] if task=="probe" else TAGS:
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.g20_gpu",task,tag],cwd=ROOT.parent,
            env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONUTF8="1"),check=True)
if __name__=="__main__":main(sys.argv[1])
