"""Only CAD Python required. Reuse the near-kit mechanical projection at z=17 mm."""
from pathlib import Path
from hashlib import sha256
import sys,json
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"near"))
from optics import select,shadows,ANG,LineString,np


def build():
    path=BASE.parent/"near"/"sight_mesh.npz"
    with np.load(path) as archive:
        a,b=select(archive,"D54","D54")
    covered=shadows(a,ANG["D54"]).union(shadows(b,ANG["D54"]))
    table=[]
    for y in np.arange(-200,201,.5):
        hit=covered.intersection(LineString([(147.,y),(165.,y)]))
        table.append([float(y),round(float(hit.bounds[2]),5) if not hit.is_empty else 147.])
    return dict(source="synthetic",mesh_sha256=sha256(path.read_bytes()).hexdigest(),
              note="Conservative farthest blocked x from x=147..165 for each mechanical y-left. Original D54 light kit.",
              profile=table)


if __name__=="__main__":
    report=build()
    print(report["profile"][400])
    (BASE/"shadow_profile.json").write_text(json.dumps(report,indent=1)+"\n",encoding="utf8")
