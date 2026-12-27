"""Check on-demand replay payloads using only the Python standard library."""
from array import array
import base64,gzip,json,sys,struct
def fp(a):return struct.unpack("f",struct.pack("f",a))[0]
L,R,B,T,LL,RR=map(fp,(.0335,.3665,.7335,1.2665,2.6335,2.9665))
from collections import Counter
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/whole294"
def verify(directory=OUT):
    p=directory/"review.html"
    b=p.read_bytes()
    meta=json.loads((directory/"review.json").read_text("utf8"))
    assert meta["file"]==sha256(b).hexdigest()
    source=directory/"report.json"
    report=json.loads(source.read_text("utf8"))
    assert meta["results"]==sha256(source.read_bytes()).hexdigest()
    head,body=b.decode("utf8").split("const S=",1)[1].split(",D=",1)
    del b
    h=json.loads(head)
    matches=json.loads(body.split(",$=k=>",1)[0])
    assert len(matches)==meta["games"]
    names=h["keys"]
    seen=set()
    outcomes=[Counter(),Counter()]
    total=Counter()
    for d in matches:
        group=int(d["r"]>=8);side=d["side"]
        ident=(d["seed"],side,d["r"])
        assert ident not in seen
        seen.add(ident)
        header,delta=gzip.decompress(base64.b64decode(d["code"],validate=True)).split(b"\n",1)
        state=json.loads(header)
        data=array("h")
        data.frombytes(delta)
        if sys.byteorder!="little":data.byteswap()
        assert len(data)==68*(171+len(state["routes"])*31)
        # Only the car/chess coordinates at 120 and settled are needed to recount both scoreboards.
        for k in range(68,len(data)):data[k]+=data[k-68]
        assert min(data)>=0 and max(data[::2])<=3000 and max(data[1::2])<=2000
        mask={};warn={};matchwarn={}
        for j,row in enumerate(state["routes"]):
            arm,seq,b0,b1,a0,a1,win,alerts,whole=row
            assert arm not in mask and 0<=seq<27
            for t,ref in ((200,[b0,b1]),(201,[a0,a1])):
                score=[0,0]
                entries=state["edges"][2*j+t-200]
                exact={a:(u,v) for a,u,v in entries}
                assert len(exact)==len(entries)
                pos=(t+31*j)*68+4
                for i,(v,c) in enumerate(zip(state["values"],state["colors"])):
                    x,y=data[pos+2*i:pos+2*i+2]
                    inside=733.5<y<1266.5 and (33.5<x<366.5 if c==1 else 2633.5<x<2966.5)
                    u=x if c==1 else 3000-x
                    near=33<=u<=367 and 733<=y<=1267 and (u in (33,34,366,367) or y in (733,734,1266,1267))
                    assert near==(i in exact)
                    if near:
                        qx,qy=exact.pop(i)
                        assert fp(qx)==qx and fp(qy)==qy and max(abs(qx*1000-x),abs(qy*1000-y))<=.501
                        actual=B<qy<T and (L<qx<R if c==1 else LL<qx<RR)
                        total["precision_changes"]+=int(inside!=actual)
                        inside=actual
                    if inside:score[int(c!=1+side)]+=v
                assert not exact
                assert score==ref,(ident,arm,t,score,ref)
            assert int(a0>a1 or (a0==a1 and side==state["gold"]))==win
            mask[arm]=win;warn[arm]=alerts;matchwarn[arm]=whole
            assert whole>=alerts>=0
            total["routes"]+=1
        left,right=state["paths"][:2]
        assert left in mask and right in mask and mask[right]-mask[left]==d["delta"]
        for k,new in enumerate([left,right]):
            q=outcomes[group]
            q[k,"win"]+=mask[new]
            q[k,"alert"]+=int(warn[new]>0)
            q[k,"match_alert"]+=int(matchwarn[new]>0)
        for key in ("mid","late"):
            summary=state[key]
            assert all(abs(sum(y)-1000)<=3 for y in summary["pred"])
            assert all(0<=y<=1000 for y in summary["turn"]+summary["far"])
            if not summary["ready"]:assert not summary["act"]
        total["family" if group else "external"]+=1
    for group,kind in enumerate(("external","family")):
        actual=report["paired"][kind]
        assert actual["n"]==total[kind]
        for j,k in enumerate(("read","whole")):
            for metric in ("win","alert","match_alert"):
                assert outcomes[group][j,metric]==actual["plans"][k][metric],(group,k,metric)
    assert h["n"]==total["external"] and h["a"]==outcomes[0][0,"win"] and h["b"]==outcomes[0][1,"win"]
    return dict(boards=len(seen),**total)
if __name__=="__main__":print(json.dumps(verify()))
