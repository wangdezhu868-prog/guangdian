"""Single-page passive risk review. No external assets."""
import csv,json
import numpy as np
from strategy_v2.g14_design import OUT,ROOT,load,sha

def page():
    result=load(OUT/"report.json")
    data=[]
    for a,base in enumerate(("ppo","vision")):
        f=OUT/(base+".npz")
        assert result[base]["sha"]==sha(f)
        with np.load(f,allow_pickle=False) as h:z=dict(h)
        source=ROOT/"results/g13"/base/"pairs.csv"
        assert sha(source)==load(source.parent/"verified.json")["archive"]["pairs.csv"]
        with source.open(encoding="utf-8-sig") as handle:rows=list(csv.DictReader(handle))
        assert len(rows)==1920
        assert np.array_equal(z["tick"].reshape(1920,9),np.broadcast_to(np.arange(20,29),(1920,9)))
        for i,r in enumerate(rows):
            j=i*9
            assert int(r["board"])==z["board"][j] and int(r["side"]=="white")==z["side"][j]
            assert int(r["domain"]=="random")==z["random"][j] and int(r["mirror"]=="B")==i//480%2
            assert {"win":0,"loss":1}.get(r["baseline_result"],2)==z["y"][j]
            row=[a,int(r["board"]),r["mirror"],int(z["side"][j]),r["opponent"],int(z["random"][j]),
                 int(z["y"][j]),int(r["request"])]
            for k in ("network","forest"):
                y=z[k][j:j+9]
                row.append(np.rint(y[:,1]*1000).astype(int).tolist())
            y=z["network"][j:j+9,3:].reshape(9,2,6)
            row.extend([y.argmax(-1).tolist(),z["d"][j:j+9].tolist(),np.rint(y.max(-1)*100).astype(int).tolist()])
            data.append(row)
    h=(ROOT/"g14_review.html").read_text("utf8")
    out=OUT/"review.html"
    out.write_text(h.replace("%%GAMES%%",json.dumps(data,separators=(",",":"))),"utf8")
    print(len(data),out.stat().st_size,sha(out))
if __name__=="__main__":page()
