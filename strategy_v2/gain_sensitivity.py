"""Second implementation of the balanced study's pairing, with invalid-result bounds."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent/"results"/"gain"/"balanced"
def read(f):return json.loads((OUT/f).read_text("utf8"))

def main():
    plan=read("plan.json")
    official=read("audit.json")
    rivals=plan["rivals"]
    r=Counter()
    faults=Counter()
    actions=Counter()
    n=plan["n"]
    blocks=[]
    for tag in plan["domains"]:
        d=read(tag+"/games.json")
        m=len(rivals)*n*2
        assert len(d["points"])==2*m
        b=np.zeros((n,5))
        for i,op in enumerate(rivals):
            for j in range(n):
                tmp=[]
                for color in [0,1]:
                    index=2*(i*n+j)+color
                    a=plan["assignments"][tag][i][j][color]
                    ix=[index+m*a,index+m*(1-a)]
                    assert [d["assignment"][k] for k in ix]==[0,1]
                    p=[d["points"][k] for k in ix]
                    for arm,k in enumerate(ix):
                        if p[arm]<0:
                            faults[plan["arms"][arm]+"_"+str(d["health"][k])]+=1
                    # Honor every measured outcome, vary only missing win indicators.
                    low=[int(x==1) for x in p]
                    high=[int(x<0 or x==1) for x in p]
                    b[j,1]+=low[1]-high[0]
                    b[j,2]+=high[1]-low[0]
                    tmp.append((min(p)>=0,low[1]-low[0],d["memory"][ix[1]]))
                if all(row[0] for row in tmp):
                    for ok,net,mem in tmp:
                        r[op]+=net
                        b[j,0]+=net
                        b[j,3]+=1
                        for k,label in {0:"opens",1:"revise",2:"response",3:"replan",5:"to_base",10:"to_draw_recall",11:"to_deliver"}.items():
                            actions[label]+=int(mem[k])
                        actions["games_revised"]+=int(mem[1]>0)
                b[j,4]+=2
        assert b[:,3].sum()==official[tag]["n"] and b[:,0].sum()==official[tag]["net"]
        blocks.append(b)
    z=sum(a.sum(0) for a in blocks)
    rng=np.random.default_rng(78621)
    bootstrap=sum(a[rng.integers(n,size=(16384,n))].sum(1) for a in blocks)
    ci=np.percentile(bootstrap[:,1:3]/bootstrap[:,4,None]*100,[2.5,97.5],axis=0)
    out=dict(scope="Post hoc extremes on all rows, no additional matches. Opponent and action counts on complete matched rows only.",
             by_rival=r,action=actions,invalid=faults,paired=int(z[3]),net=int(z[0]),
             all=int(z[4]),possible_net=z[1:3].tolist(),possible_pp=(100*z[1:3]/z[4]).tolist(),
             pessimistic_ci=ci[:,0].tolist(),optimistic_ci=ci[:,1].tolist())
    assert sum(r.values())==official["combined"]["net"]
    (OUT/"sensitivity.json").write_text(json.dumps(out,indent=2,allow_nan=False),"utf8")
    print(out)
if __name__=="__main__":main()
