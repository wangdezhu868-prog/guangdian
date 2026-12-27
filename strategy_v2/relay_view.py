"""Independent replay of qpos grouped by side. Millimeter truth for the viewer only."""
import json
import numpy as np
from strategy_v2.pulse_data import read,digest,save,ROOT
OUT=ROOT/"results/relay"
def changes(positions):
    delta=positions[1:]!=positions[:-1]
    out=[]
    for z,mask in zip(positions[1:],delta):
        idx=np.flatnonzero(mask)
        out.append(np.stack((idx,z[idx]),1).reshape(-1).tolist())
    prev=positions[0].copy()
    for b,x in zip(out,positions[1:]):
        prev[b[::2]]=b[1::2]
        assert np.array_equal(prev,x)
    return out
def build():
    tag="random"
    p=OUT/tag
    summary=read(OUT/"report.json")
    assert digest(p/"data.npz")==summary[tag]["proof"]["data"]
    assert digest(OUT/"predictions.npz")==summary["second"]["archive"]
    roles=read(OUT/"protocol.json")["roles"]
    with np.load(p/"data.npz",allow_pickle=False) as f:
        d={k:f[k] for k in ("board","start","color","value","first_board_mm","board_mm","first_seq","seq",
            "role","side","gate","control","first_option","track","actual","first_base","at3","score","regular",
            "risk","delta","points","cmd","first_act")}
    with np.load(OUT/"predictions.npz",allow_pickle=False) as f:v=dict(f)
    g=read(OUT/"random_gold.json")["result"]
    valid=(d["points"]>=0)
    ext=d["role"]<8
    valid[ext]&=(d["regular"][ext]>=0)|np.array(g["valid"],dtype=bool)[:,None]
    ids=np.flatnonzero(valid.all(1)&(d["control"]>0))
    def prob(x):return np.round(x*1000).astype(int).tolist()
    data=[]
    for i in ids:
        a=int(d["control"][i]);s=int(v["selected"][i])
        assert s==2*i+a-1
        group=[0,a,a*2+2,a*2+3]
        assert group==([0,1,4,5] if a==1 else [0,2,6,7])
        def val(k):return d[k][i]
        leaves=[]
        for j in group:
            r=0 if j==0 else a
            xy=np.concatenate((val("start")[None],val("first_board_mm")[r],val("board_mm")[j]),0)
            assert xy.shape==(31,68)
            stage=np.concatenate((val("first_seq")[r],val("seq")[j]))[::4]
            leaves.append(dict(path=changes(xy),phase=stage.tolist(),code=j,second=int(val("actual")[j]),
                  score=val("score")[j].astype(int).tolist(),mid=val("at3")[j,2:4].astype(int).tolist(),
                  alert=bool((val("risk")[j]>val("first_base")[0,4:7]).any())))
        selected={k:group.index(int(v[k][i])) for k in ("old","selective","relay","raw")}
        data.append(dict(board=int(val("board")),role=roles[val("role")],side=int(val("side")),first=a,
           ext=bool(ext[i]),branch=leaves,selected=selected,at0=val("first_base")[0,2:4].astype(int).tolist(),
           option=int(val("first_option")[a]),start=val("start").tolist(),color=val("color").tolist(),
           value=val("value").tolist(),tree=prob(val("delta")),gold=int(g["winner"][i]) if ext[i] else None,
           pair=prob(v["pair"][s]),truth=int(v["pair_label"][s]),available=bool(val("track")[a]),
           val=prob(v["val"][s]),effect=prob(v["effect"][s]),turn=prob(v["change"][s]),
           direction=prob(v["direction"][s]),outdir=v["dir_label"][s].tolist()))
    audit=read(OUT/"discs.json")
    assert audit["post"]==digest(OUT/"post.json") and read(OUT/"post.json")["report"]==digest(OUT/"report.json")
    def key(z):return z["board"],z["role"],z["side"]
    by_key={key(z):z for z in audit["rows"]}
    for z in data:
        z["inspection"]=by_key.get(key(z))
        if z["inspection"]:
            assert z["inspection"]["settled"]==[z["branch"][k]["score"] for k in (1,z["selected"]["relay"])]
    assert sum(z["inspection"] is not None for z in data)==len(audit["rows"])
    rec=summary["paired"]["external"]
    top=dict(n=rec["n"],old=rec["plans"]["old"]["win"],candidate=rec["plans"]["selective"]["win"],
          diff=rec["effect"]["selective_old_win"],extra=rec["change"]["selective_old"]["n"])
    tpl=ROOT/"relay_review.html"
    dst=OUT/"review.html"
    body=tpl.read_text("utf8").replace("@@SUMMARY@@",json.dumps(top)).replace("@@DATA@@",json.dumps(data,separators=(",",":"),allow_nan=False))
    dst.write_text(body,"utf8")
    info=dict(cases=len(data),external=sum(z["ext"] for z in data),sha=digest(dst),size=dst.stat().st_size,source=digest(tpl),
            report=digest(OUT/"report.json"),generator=digest(ROOT/"relay_view.py"))
    save(OUT/"review.json",info)
    print(info)
if __name__=="__main__":build()
