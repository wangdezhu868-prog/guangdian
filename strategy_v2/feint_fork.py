"""Matched suffix experiment. No referee telemetry goes to the player."""
import argparse
import json
from time import monotonic

import torch
import warp as wp

from strategy_v2.feint_arena import OUT, Games, code, config, digest, ROOT, save
from strategy_v2.feint_view import build

FORK = 134  # 20.1 s, first macro tick that can open a read option
RIVALS = ["chase","returner","bank","read","direct","press"]
ARMS = ["bank","direct","read","repeat"]


def record(g):
    a = g.arena
    q = wp.to_torch(a.data.qpos)
    xy = torch.cat((q[:,:4].reshape(-1,2,2),q[:,4:].reshape(-1,32,3)[:,:,:2]),1)
    s = g.state[g.player]
    # State, motion, and pose refer to the action just selected and the ends
    # of the corresponding 150 ms steps. Scores are in physical color order.
    return (xy*1000.).round().int(),wp.to_torch(a.live_score).clone(),torch.stack((
        s[:,0],g.mode[g.player],s[:,7]+s[:,9],wp.to_torch(a.foul_counts)[g.idx,g.side,2]),1).int()


def stack(frames):
    return tuple(torch.stack(series,1) for series in zip(*frames))


def extract(g,log,init,score0,reset0):
    xy,score,status = log
    idx = torch.arange(g.n,device=g.device)
    q = xy[idx,:,1-g.side]
    depth = torch.where(g.side[:,None]==0,q[...,0],3000-q[...,0])
    y = q[...,1]-1000
    ox,oy = init.unbind(1)
    # Through 5.25 s from initial decision. Count sustained (two samples) movements
    # in the same time window, including spontaneous ones in the controls.
    gone = ((depth<2180) | (abs(y)>380)) & (
        ((ox[:,None]-depth)>260) | (abs(y-oy[:,None])>250))
    back = (depth-ox[:,None]>370) & (depth>1360)
    def held(a):
        return (a[:,1:18] & a[:,:17]).any(1)
    seen = score.gather(2,g.order[:,None,:].expand(-1,score.size(1),-1))
    return dict(away=held(gone),returned=held(back),restart=status[:,17,3]!=reset0,
                hit=status[:,-1,2]>0,stage0=status[:,0,0],own_delta=seen[:,31,0]-score0[:,0],
                rival_delta=seen[:,31,1]-score0[:,1])


def replay(out,g,results,logs,init,layouts):
    read = results["read"]
    base = results["bank"]
    direct = results["direct"]
    ok = (read["points"]>=0) & (direct["points"]>=0) & (base["points"]>=0)
    ok &= ~read["restart"] & ~base["restart"] & ~direct["restart"]
    cases = []
    def take(title,mask):
        options = torch.where(ok & mask)[0]
        if len(options)==0:
            return
        i = int(options[0])
        ok[i]=False
        case = dict(title=title+" · #"+str(i),side=i%2,rival=RIVALS[i//(2*layouts)],
                    colors=wp.to_torch(g.arena._colors)[i].tolist(),values=wp.to_torch(g.arena._values)[i].tolist(),
                    dt=.30,start=(FORK+1)*.15,arms=[])
        for a in ARMS[:3]:
            xy,score,flags = (v[i].tolist() for v in logs[a])
            frames = [dict(xy=x,score=s,stage=int(p[0]),intent=int(p[1]),hits=int(p[2]))
                      for x,s,p in zip(xy,score,flags)]
            case["arms"].append(dict(name=a,points=float(results[a]["points"][i]),frames=frames))
        cases.append(case)
    for stage,key,name in [(1,"away","诱离门前"),(3,"returned","诱使回防")]:
        opened = read["stage0"]==stage
        diff = opened & read[key] & ~base[key]
        take(name+" · 响应且赛果优于直攻",diff & (read["points"]>direct["points"]))
        take(name+" · 仅诱导线相对原打法出现响应",diff)
        take(name+" · 对手未响应",opened & ~read[key])
    take("变招失利", (read["stage0"]>0) & (read["points"]<direct["points"]))
    if not cases:
        take("同局面对照",ok)
    src = out/"cases.json"
    src.write_text(json.dumps(dict(cases=cases),ensure_ascii=False),encoding="utf8")
    build(src,out/"replay.html")


@torch.no_grad()
def run(args):
    t0 = monotonic()
    out = OUT/args.name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"fork.json").exists():
        raise FileExistsError(out)
    pairs = [("read",b) for b in RIVALS]
    meta = config(args,pairs)
    meta.update(branches=ARMS,fork_tick=FORK,primary="regulation points, matched suffix")
    meta["sha256"]["strategy_v2/feint_fork.py"]=digest(ROOT/"feint_fork.py")
    save(out/"manifest.json",meta)
    g = Games(2*args.layouts*len(pairs),shared_localization=True)
    print("Fork",g.n,"worlds",flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs)
        for t in range(FORK):
            g.tick(t)
        snap = g.snapshot()
        q = wp.to_torch(g.arena.data.qpos)[:,:4].reshape(g.n,2,2)
        pos = (q[g.idx,1-g.side]*1000.).round().int()
        init = torch.stack((torch.where(g.side==0,pos[:,0],3000-pos[:,0]),pos[:,1]-1000),1)
        score0 = wp.to_torch(g.arena.live_score).gather(1,g.order)
        reset0 = wp.to_torch(g.arena.foul_counts)[g.idx,g.side,2]
        results,logs = {},{}
        for a in ARMS:
            g.rewind(FORK,snap)
            g.code[g.player] = code("bank" if a=="repeat" else a)
            g.assign()
            frames = []
            for t in range(FORK,g.arena.max_control_steps):
                g.tick(t)
                if t==FORK:
                    frame = torch.cat((wp.to_torch(g.arena.cars_v2).flatten(1),g.ctx[g.player],
                                       g.now[g.player],g.future[g.player].flatten(1)),1)
                    if a=="bank":
                        ref = frame.clone()
                    elif not torch.equal(ref,frame):
                        raise RuntimeError("Initial local information differs")
                if t<FORK+120 and (t-FORK)%2==0:
                    frames.append(record(g))
            logs[a]=stack(frames)
            result = g.result()
            result.update(extract(g,logs[a],init,score0,reset0))
            results[a]=result
            print(a,"pts",float(result["points"].mean()),"seconds",round(monotonic()-t0,2),flush=True)
        data = {a:{k:v.tolist() for k,v in r.items()} for a,r in results.items()}
        save(out/"fork.json",dict(arms=data,initial=init.tolist(),score=score0.tolist()))
        replay(out,g,results,logs,init,args.layouts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--layouts",type=int,default=16)
    p.add_argument("--dr",action="store_true")
    run(p.parse_args())
