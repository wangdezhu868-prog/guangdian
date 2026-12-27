"""Measure the final on-disk STL exterior independently of the STEP generator."""
from pathlib import Path
import json,math
import trimesh
from shapely.geometry import Point,MultiLineString

R=Path(__file__).resolve().parent


def check(key):
    mesh=trimesh.load_mesh(R/"stl"/(key+".stl"))
    mesh.apply_translation([.15,.15,3])
    h=int(key[1:])/2
    result=[]
    for z in (3.1,5.5,8.5,12.5,16.9):
        seg=trimesh.intersections.mesh_plane(mesh,plane_normal=(0,0,1),plane_origin=(0,0,z))
        section=MultiLineString(seg[:,:,:2].tolist())
        residual=[]
        for y in (0,8,17,80,127,136,h-.6,h,154,158,160):
            x=h-.6+math.sqrt(34.1**2-max(0,y-(h-.6))**2)
            if not y:x=h+math.sqrt(33.5**2-.15**2)
            for a,b in ((x,y),(y,x)):
                residual.append(abs(Point(a,b).distance(section)-33.5))
        gap=Point(165,155).distance(section)-16
        assert gap>1 and max(residual)<.005
        result.append(dict(height_mm=z,max_contact_error_mm=round(max(residual),6),D54_d32_marker_gap_mm=round(gap,4)))
    return result


if __name__=="__main__":
    data={k:check(k) for k in ("L296","L297","L298")}
    (R/"print_check.json").write_text(json.dumps(data,indent=1)+"\n","utf8")
    print({k:d[0] for k,d in data.items()})
