"""Optional one-time CPU CAD export. Never write to the original near directory."""
import sys
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEAR = HERE.parent / 'near'

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(NEAR))
    import optics as cad
    import shapely as sh

    with cad.np.load(NEAR/'sight_mesh.npz') as mesh:
        body, sonar = cad.select(mesh, 'D54', 'D54')
    cam = cad.ANG['D54']
    screen = cad.shadows(body, cam).union(cad.shadows(sonar, cam))
    image = cad.coverage(cam)[0]
    roi = cad.Polygon(json.loads((NEAR/'roi_check.json').read_text())['D54']['points_y_left_mm'])
    assert image.covers(roi) and abs(screen.distance(roi)-12.39)<.001
    output = dict(cam=cam, shadow_wkb=sh.to_wkb(screen, hex=True), image_xy=list(image.exterior.coords),
                  inputs={key:hashlib.sha256((NEAR/key).read_bytes()).hexdigest()
                          for key in ('sight_mesh.npz','geometry.py','optics.py','D54_template.csv','roi_check.json')})
    (HERE/'shadow.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf8')
    print(cam, screen.bounds, screen.area, screen.distance(roi))
