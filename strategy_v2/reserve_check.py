"""Check every compressed replay and both scoreboards using the saved goal masks. Standard library only."""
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
        if internal:continue
        for name,i in (("reserve",rec["plan"]),("selective",0),("tree",v["gain"]),("relay",v["prior"]),
                        ("commit",rec["commit"]),("repeat",9)):
            success[name]+=resolved[i]
        assert resolved[rec["plan"]]-resolved[0]==rec["delta"]
        changes[rec["delta"]]+=1
    for k in ("external","internal"):
        assert totals[k]==report["paired"][k]["n"]
    for k in success:assert success[k]==report["paired"]["external"]["plans"][k]["win"]
    assert changes[1]==meta["counts"]["plus"] and changes[-1]==meta["counts"]["minus"]
    return dict(n=len(ids),domains=dict(totals),terminal_paths=len(ids)*10,external_wins=dict(success))
if __name__=="__main__":
    print(json.dumps(run(Path(__file__).resolve().parent/"results/reserve")))
