"""Independent dry run through the existing homography tool. No hardware results."""
from pathlib import Path
import csv, json, math, tempfile
from ..electronics.calibrate_rig import convert
from ..rival.bench import check

def run():
    out=Path(__file__).resolve().parent
    with (out.parent/"electronics"/"rig_targets.csv").open(encoding="utf8") as src:
        rows=list(csv.DictReader(src))
    front=[r for r in rows if r["camera"]=="front"]
    c=json.loads((out/"sight.json").read_text())
    fx,fy=c["K"][0][0],c["K"][1][1]
    a=math.radians(c["pitch_deg"])
    ca,sa=math.cos(a),math.sin(a)
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)
        with (work/"ideal.csv").open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(front[0]))
            w.writeheader()
            for r in rows:
                if r["camera"] not in ("front","rear"): continue
                sign=1 if r["camera"]=="front" else -1
                x=sign*float(r["x_forward_mm"])-116.
                y=sign*float(r["y_left_mm"])
                h=240.-float(r["z_mm"])
                assert (int(x+116),int(y))==tuple(int(front[int(r["marker"])][k]) for k in ("x_forward_mm","y_left_mm"))
                depth=x*ca+h*sa
                w.writerow(dict(r,u_undist=960-fx*y/depth,v_undist=540+fy*(h*ca-x*sa)/depth))
        convert(work/"ideal.csv",work/"check",1920,1080,.2,False)
        result=json.loads((work/"check"/"errors.json").read_text())
        assert set(result)=={"front","rear"}
        cals={key:json.loads((work/"check"/(key+".json")).read_text()) for key in result}
        with (out/"targets"/"rival_ground.csv").open("r",encoding="utf8") as src:
            markers=list(csv.DictReader(src))
        for row in markers:
            sign=1 if row["camera"]=="front" else -1
            x=sign*float(row["near_x_mm"])-116.
            y=sign*float(row["near_y_mm"])
            depth=x*ca+240.*sa
            row.update(observed_u=960-fx*y/depth,observed_v=540+fy*(240.*ca-x*sa)/depth)
        ground=check(markers,cals,centers={"front":[116,0,240],"rear":[-116,0,240]})
        assert all(d["n"]==12 and d["max_mm"]<.2 for d in ground.values())
        result["floor"]={key:dict(n=v["n"],max_mm=v["max_mm"]) for key,v in ground.items()}
        result["provenance"]="ideal synthetic pinhole, no optical measurements"
        (out/"chain_test.json").write_text(json.dumps(result,indent=2),"utf8")
if __name__=="__main__":
    run()
