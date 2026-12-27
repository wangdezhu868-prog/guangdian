"""Analyze passive gravity-only test logs. Never outputs controller configuration."""
from pathlib import Path
import csv,json,math,statistics,sys,argparse
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from hardware_v3.touch_io.calibrate import read,single,extract
ANGLES=(0.,15.,22.5,30.,45.,60.,45.,30.,22.5,15.,0.)
FIELDS=("run_id","target_deg","measured_deg","source_log")
def require(value,msg):
    if not value:raise ValueError(msg)
def template():
    with (HERE/"tilt_template.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        for i,t in enumerate(ANGLES):
            w.writerow([f"s{i:02d}",t,"",f"s{i:02d}.json"])
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
         '<g font-family="sans-serif" fill="#112d40"><text x="15" y="17" font-size="5">M294 / PET   8 x 35 mm   /   32 + 8 spare</text>',
         '<text x="15" y="26" font-size="3.6">100% scale   |   solid = cut    |    dashed = bond guide only</text></g>']
    for row in range(4):
        for col in range(10):
            x=16+18*col
            y=38+49*row
            svg.append(f'<rect x="{x}" y="{y}" width="8" height="35" fill="none" stroke="#162b38" stroke-width=".12"/>')
            for z in (y+6,y+29):
                svg.append(f'<path d="M{x-1} {z}h10" stroke="#bc4512" stroke-width=".12" stroke-dasharray=".8 .7"/>')
    svg.extend(['<path d="M16 255h100 M16 252v6 M116 252v6" stroke="#173855" stroke-width=".18"/>',
               '<text x="52" y="264" font-size="4">100 mm</text>',
               '<text x="16" y="276" font-size="4">6 + 23 + 6 mm    /    same film direction on all four strips</text></svg>'])
    (HERE/"PET_A4.svg").write_text("\n".join(svg),encoding="utf8")

def summarize(records,mass_g,ref_rest,ref_press):
    require(len(records)==len(ANGLES),"incomplete")
    require(math.isfinite(mass_g) and 0<mass_g<=50,"weigh_moving_plate_g")
    span=ref_rest-ref_press
    require(span>=120 and 35<=ref_press<ref_rest<3900,"invalid_horizontal_reference")
    table=[]
    for i,(target,pair) in enumerate(zip(ANGLES,records)):
        angle,signals=pair
        require(math.isfinite(angle) and abs(target-angle)<=1.5,"check_measured_angle")
        require(len(signals)==3 and all(math.isfinite(q) and 35<=q<3900 for q in signals),"stationary_data")
        median=statistics.median(signals)
        table.append(dict(run_id=f"s{i:02d}",measured_deg=angle,
                      normal_est_mN=mass_g*9.80665*math.sin(math.radians(angle)),
                      signal_median=median,fraction=(ref_rest-median)/span,
                      within_range=(max(signals)-min(signals))/span))
    issues=[]
    if max(row["within_range"] for row in table)>.10:issues.append("within_plateau_drift")
    if max(abs(table[i]["fraction"]) for i in (0,-1))>.10:issues.append("rest_drift")
    if any(not -.2<=p["fraction"]<=1.16 for p in table):issues.append("out_of_travel")
    if any(p["fraction"]>q["fraction"]+.05 for side in [table[:6],table[::-1][:6]] for p,q in zip(side,side[1:])):
        issues.append("non_monotonic")
    hyst=max(abs(table[i]["fraction"]-table[-1-i]["fraction"]) for i in range(5))
    if hyst>.15:issues.append("large_up_down_difference")
    def bracket(direction):
        seq=table[::direction][:6]
        return next(([a["normal_est_mN"],b["normal_est_mN"]] for a,b in zip(seq,seq[1:])
                     if a["fraction"]<.30<=b["fraction"]),None)
    crossings=[bracket(s) for s in (1,-1)]
    if any(x is None for x in crossings):issues.append("no_30pct_crossing")
    return dict(prototype_only=True,table=table,mass_g=mass_g,max_up_down_at_nominal_angle=hyst,
       issues=issues,crossing_30pct_mN_up_down=None if issues else crossings)

def analyze(plan,reference,mass_g):
    ref=read(reference)
    r=single(ref)
    require(not ref.get("stationary") and r["channel"]=="front.plus","horizontal_hand_press_A")
    require(ref["source"] in ("pi","synthetic"),"source")
    ref_rows,_=extract(ref)
    dev=ref_rows[0]["device"]
    seen={ref["start_ns"]}
    p=r["plateaus"]
    rest=p["idle"]["signal"]["p50"]
    press=p["selected"]["signal"]["p50"]
    require(abs(r["return_drift_counts"])<=.1*(rest-press),"reference_drift")
    sessions=[]
    with plan.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    require(len(rows)==len(ANGLES),"complete_up_down_plan")
    for i,(row,t) in enumerate(zip(rows,ANGLES)):
        require(row["run_id"]==f"s{i:02d}" and float(row["target_deg"])==t,"run_order")
        angle=float(row["measured_deg"])
        raw=read(plan.parent/row["source_log"])
        require(raw.get("stationary") is True and raw["start_ns"] not in seen,"reused_or_hand_pressed")
        seen.add(raw["start_ns"])
        require(raw["source"]==ref["source"] and raw["setup"]==ref["setup"] and raw["channel"]==1,"mixed_setups")
        stat=single(raw)
        sequence,_=extract(raw)
        require(sequence[0]["device"]==dev,"device_changed")
        sessions.append((angle,[stat["plateaus"][w]["signal"]["p50"] for w in ("idle","selected","return_idle")]))
    return dict(source=ref["source"],setup=ref["setup"],device=dev,**summarize(sessions,mass_g,rest,press))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--template",action="store_true")
    p.add_argument("--plan",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--mass-g",type=float)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.template: template()
    else:
        if not all((a.plan,a.reference,a.mass_g,a.out)):p.error("need plan, reference, mass and out")
        result=analyze(a.plan,a.reference,a.mass_g)
        with a.out.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,allow_nan=False)
        print("prototype only",result["source"],result["issues"])
