"""Validate the entire calibrated region, not only its corner pixels."""
from optics import *
def verify():
    with np.load(ROOT/"sight_mesh.npz") as zz:parts={k:zz[k] for k in zz}
    results={}
    for key,points in {"N45":[[175,100],[175,-100],[950,-780],[950,780]],
                       "D54":[[165,155],[165,-155],[615,-440],[615,360]]}.items():
        cam=ANG[key]
        full,_,_=coverage(cam)
        screen=shadows(np.concatenate(select(parts,key,key)),cam)
        poly=Polygon(points)
        outside=poly.difference(full).area
        blocked=poly.intersection(screen).area
        uvs=[ray(x,y,17,cam) for x,y in points]
        margin=min(min(u,v,W-u,H-v) for u,v in uvs)
        assert outside<=.0001 and blocked<=.0001 and margin>0
        if key=="D54":
            with (ROOT/"D54_template.csv").open(encoding="utf8") as f:rows=list(csv.DictReader(f))
            for i,r in enumerate(rows):
                p=Point(float(r["x_forward_mm"]),float(r["y_left_mm"]))
                assert poly.covers(p)
                if i<4:assert tuple(p.coords[0])==tuple(points[i])
        result=dict(points_y_left_mm=points,points_y_right_mm=[[x,-y] for x,y in points],
                    all_inside=full.covers(poly),area_mm2=poly.area,outside_mm2=outside,blocked_mm2=blocked,
                    min_image_edge_px=round(margin,3),min_shadow_gap_mm=round(poly.distance(screen),3),
                    ideal_corners_px=np.round(uvs,3).tolist(),contact_x_180_5_mm_y_left_extent_mm=[
                    round(v,3) for v in poly.intersection(LineString([(180.5,-400),(180.5,400)])).bounds[1:4:2]])
        print(key,result,flush=True)
        results[key]=result
    (ROOT/"roi_check.json").write_text(json.dumps(results,indent=2),"utf8")
if __name__=="__main__":verify()
