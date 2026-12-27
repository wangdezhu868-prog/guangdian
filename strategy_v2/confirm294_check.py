"""Independent check of the local replay, signed counts, both scoreboards and opponent-gate flags. Python standard library."""
import base64,gzip,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
from array import array
import sys
def run(p):
    def read(name):return json.loads((p/name).read_text("utf-8"))
    def digest(name):return sha256((p/name).read_bytes()).hexdigest()
    info=read("review.json")
    assert digest("review.html")==info["sha"] and digest("report.json")==info["report"]
    report=read("report.json")
    text=(p/"review.html").read_text("utf-8")
    header,content=text.split("const S=",1)[1].split(", D=",1)
    meta=json.loads(header)
    all_rows=json.loads(content.split(", $=id=>",1)[0])
    assert len(all_rows)==info["cases"]
    assert meta["n"]==report["paired"]["primary"]["n"]
    success=Counter()
    changes=Counter()
    totals=Counter()
    ids=set()
    events=Counter()
    fx=read("feedback.json")
    assert digest("feedback.json")==info["feedback"]
    for rec in all_rows:
        key=rec["id"],rec["side"],rec["r"]
        assert key not in ids
        ids.add(key)
        n=196*68
        data=gzip.decompress(base64.b64decode(rec["payload"],validate=True))
        frames=array("h")
        frames.frombytes(data[:2*n])
        if sys.byteorder!="little":frames.byteswap()
        for j in range(68,len(frames)):frames[j]+=frames[j-68]
        assert min(frames)>=0 and max(frames[::2])<=3000 and max(frames[1::2])<=2000
        v=json.loads(data[n*2:])
        assert len(v["status"])==10 and len(v["clock"])==10
        assert all(0<t<=3000 and t%25==0 for t in v["clock"])
        side=rec["side"]
        internal=rec["r"]>=8
        group="internal" if internal else "external"
        totals[group]+=1
        assert len(v["colors"])==32 and v["colors"].count(1)==v["colors"].count(2)==16
        resolved=[]
        for j in range(10):
            for name,board in (("end","status"),("stop","stopped")):
                mask=v[name][j]
                score=[0,0]
                for k,value in enumerate(v["values"]):
                    if (mask>>k)&1:score[int(v["colors"][k]!=side+1)]+=value
                assert score==v[board][j]
            a,b=v["status"][j]
            winner=-1 if a==b else side if a>b else 1-side
            assert winner==v["reg"][j]
            resolved.append(int((winner if winner>=0 else rec["gold"])==side))
        assert len(rec["cal"])==4 and all(len(vv)==2 and 0<=min(vv)<=max(vv)<=1000 for vv in rec["cal"])
        a,b=divmod(rec["plan"],3)
        assert a in (0,1,2) and b in (0,1,2) and rec["commit"]==3*a
        assert rec["probe"]==(v["decision"][2]==1)
        # Displayed advantage is rounded to .001; a near-threshold decision can round to .025.
        for idx,q,ok in ((a,v["estimate"],v["decision"][1]),(b,v["updated"][a],v["fresh"][a])):
            assert len(q)==3 and q[0]==0
            if idx:assert ok and q[idx]>=25 and q[idx]==max(q)
            elif ok:assert max(q)<=25
        def inside(t):
            x,y=frames[t*68+2*(1-side):t*68+2*(1-side)+2]
            return (x>=2600 if side==0 else x<=400) and abs(y-1000)<=300
        states=[(inside(10),inside(10+10*a)),(inside(40+48*a),inside(40+16*(3*a+b)))]
        truth=dict(turn=v["ma"][a]!=v["ma"][0] or v["la"][a][b]!=v["la"][a][0],
                   depart=(True,False) in states,returned=(False,True) in states)
        for key,y in truth.items():
            assert rec[key]==y
            if y and not internal:events[key]+=1
        if internal:continue
        for name,i in (("greedy",rec["plan"]),("selective",0),("reserve",v["gain"]),("relay",v["prior"]),
                        ("firstonly",rec["commit"]),("repeat",9)):
            success[name]+=resolved[i]
        assert resolved[rec["plan"]]-resolved[0]==rec["delta"]
        changes[rec["delta"]]+=1
    for k in ("external","internal"):
        assert totals[k]==report["paired"][k]["n"]
    for k in success:assert success[k]==report["paired"]["external"]["plans"][k]["win"]
    assert changes[1]==meta["counts"]["plus"] and changes[-1]==meta["counts"]["minus"]
    assert all(events[k]==fx[k]["n"] for k in ("turn","depart","returned"))
    return dict(events=dict(events),n=len(ids),domains=dict(totals),terminal_paths=len(ids)*10,external_wins=dict(success))
if __name__=="__main__":
    print(json.dumps(run(Path(__file__).resolve().parent/"results/confirm294")))
