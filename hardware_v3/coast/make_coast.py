"""Export printable, removable fixtures; verify slide datum, travel and nominal gaps."""
import sys
sys.dont_write_bytecode=True
from design import *
import csv,trimesh,manifold3d as mf
def stl(key,obj,flip):
    assert obj.isValid() and len(obj.Solids())==1
    out=HERE/"step"/(key+".step")
    obj.exportStep(str(out))
    parts=read(out)
    assert len(parts)==1 and abs(parts[0].Volume()-obj.Volume())<.01
    if key=="C01":s=parts[0].rotate((0,0,0),(0,1,0),-90)
    else:s=parts[0].rotate((0,0,0),(1,0,0),180) if flip else parts[0]
    b=s.BoundingBox()
    path=HERE/"stl"/(key+".stl")
    s.translate((-b.xmin,-b.ymin,-b.zmin)).exportStl(str(path),tolerance=.015,
                angularTolerance=.09,relative=False,parallel=False)
    t=trimesh.load_mesh(path)
    if np.max(np.abs(t.bounds[0]))>1.e-5:
        # Round rim tessellation misses the analytic circle extremum by a fraction of a chord.
        assert np.max(np.abs(t.bounds[0]))<.04
        t.apply_translation(-t.bounds[0])
        t.export(path)
        t=trimesh.load_mesh(path)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent
    assert abs(t.volume-obj.Volume())/obj.Volume()<.001 and len(t.split(only_watertight=False))==1
    assert max(t.extents)<180 and np.max(np.abs(t.bounds[0]))<.001
    shape=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert shape.status()==mf.Error.NoError
    area=[shape.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(area)>0
    return dict(STL_mm=np.round(t.extents,3).tolist(),PETG_g=round(obj.Volume()*PETG,3),
                wt=True,connected=True,slices_at_0_2_mm=len(area),minimum_mm2=round(min(area),3))



def export(name,r):
    obj=cq.Assembly(name=name)
    for k,v in r.items():obj.add(v,name=k,color=cq.Color(*hue(k)))
    path=HERE/(name+".step")
    obj.export(str(path))
    ret=read(path)
    assert len(ret)==len(r) and all(v.isValid() for v in ret)
    assert abs(sum(v.Volume() for v in ret)-sum(v.Volume() for v in r.values()))<.1
    b=cq.Compound.makeCompound(ret).BoundingBox()
    return dict(solids=len(ret),size_mm=np.round([b.xlen,b.ylen,b.zlen],3).tolist())

def cuts(p):
    y=p["wall_center_y"]; W=p["wall_width"]
    rows=[]
    def add(k,xyz,x,y,face,detail):
        rows.append([k,*xyz,x,y,4.6,face,detail])
    for u in (18,48):
        add("guide",[600,18,12],812+p["bumper"]+u-275,9,"bottom","90deg D8.8")
    for i,v in enumerate(stations(p)):
        for x in (26,83):
            add("carrier",[100,W+76,p["carrier_thickness"]],x,v-y+W/2+38,"bottom","90deg D8.8")
        if i==1:continue
        for h in p["heights"]:
            for z in (15,36):
                add("wall_"+str(h),[W,h,p["wall_thickness"]],v-y+W/2,z+p["carrier_thickness"],"impact","through")
    with (HERE/"drill_mm.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["part","size_a","size_b","thickness","a","b","through_mm","reference_face","finish"])
        w.writerows(rows)

def sweep(p=PARAM):
    for sub in ("stl","step"):(HERE/sub).mkdir(exist_ok=True)
    parts=models(p)
    data={"parameters_mm":p,"printed":{}}
    for k,v in parts.items():
        data["printed"][k]=stl(k,v,k in ("C03","C01"))
    data["plate_petg_g"]=round(sum(v.Volume()*PETG*(3 if k=="C02" else 1) for k,v in parts.items()),3)
    cuts(p)
    ref=slide_ref()
    stop=guide(p,parts)
    assert len(ref)==102
    release=917+p["piece_d"]/2
    piece=cyl(release,428,0,p["piece_d"],p["piece_h"])
    datum={"piece":piece,"C03":parts["C03"].translate((release,428,0))}
    data["label_jig"]=dict(checks=check(datum),**export("label_jig",datum))
    # X=812 is the first touch of the unloaded soft pad, not a hard velocity prescription.
    combined={**ref,**stop,"piece":piece}
    data["release"]=dict(checks=check(combined,old=set(ref)),**export("release",combined))
    gap=min(s.distance(stop["foam"]) for s in ref.values())
    assert gap<1.e-4
    data["foam_gap_mm"]=round(gap,6)
    # Check the printed abutment and guide clearance at the full nominal foam compression.
    compressed={k:s.translate((p["bumper"],0,0)) for k,s in ref.items()}
    data["limit"]=check({**compressed,**{k:s for k,s in stop.items() if k!="foam"}},old=set(compressed))
    # All pieces and fixture positions have z >= 0, no catch surface below the disc.
    data["walls"]=[]
    for h in p["heights"]:
        w0=wall(p,parts,p["wall_x"][0],h)
        inner=check(w0)
        for wx in p["wall_x"]:
            w={k:s.translate((wx-p["wall_x"][0],0,0)) for k,s in w0.items()}
            disc=cyl(wx-p["piece_d"]/2,428,0,p["piece_d"],p["piece_h"])
            scenario={**w,**ref,**stop,"piece":disc}
            obs=check(scenario,old=set(ref)|set(stop))
            assert disc.distance(w["panel"])<.0001
            assert min(bbox(v)[2][0] for v in w.values())>-.001
            a=dict(height=h,face_mm=wx,wall_contact_x_mm=wx-p["piece_d"]/2,
                nominal_free_run_mm=wx-p["piece_d"]/2-release,inner=inner,slide=obs)
            if wx==1120:a.update(export(f"wall_{h}",scenario))
            data["walls"].append(a)
    data["pairs"]=[]
    for x in (1050,1110):
        for offset in (-20,0,20):
            other=cyl(x,428+offset,0,p["piece_d"],p["piece_h"])
            xt=x-math.sqrt(p["piece_d"]**2-offset**2)
            d=cyl(xt,428,0,p["piece_d"],p["piece_h"])
            pair={**ref,**stop,"piece":d,"second":other}
            q=check(pair,old=set(ref)|set(stop))
            assert other.distance(d)<1.e-4
            item=dict(target_x=x,offset_y=offset,first_center_x=xt,nominal_free_run_mm=xt-release,checks=q)
            if (x,offset)==(1110,20):item.update(export("pair",pair))
            data["pairs"].append(item)
    (HERE/"inspection.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data["plate_petg_g"],data["release"],data["limit"])

if __name__=="__main__":sweep()
