"""Two adhesive marker sizes are never mixed. Print the real sheet at 100%."""
from pathlib import Path
import csv,math,os
os.environ["OMP_NUM_THREADS"]="1"
import cv2
cv2.setNumThreads(1)
import numpy as np
HERE=Path(__file__).resolve().parent
D=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
def pattern(n):
    tile=cv2.aruco.generateImageMarker(D,n,6)
    img=np.pad(np.repeat(np.repeat(tile,14,axis=0),14,axis=1),14,constant_values=255)
    det=cv2.aruco.ArucoDetector(D,cv2.aruco.DetectorParameters())
    out=det.detectMarkers(img)[1]
    assert out is not None and out.ravel().tolist()==[n]
    return tile
def print_sheet():
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
          '<rect width="210" height="297" fill="white"/>',
          '<text x="14" y="15" font-size="5">COAST   /   4x4_50    /    black = 32 mm   /   A4 actual size</text>']
    for i in range(12):
        k=4 if i<6 else 7
        x,y=19+64*(i%3),25+55*(i//3)
        rows.append(f'<g transform="translate({x},{y}) scale({32/6})"><rect width="8" height="8" fill="white" stroke="#999" stroke-width=".012"/>')
        for a,b in np.argwhere(pattern(k)==0):
            rows.append(f'<rect x="{b+1}" y="{a+1}" width="1" height="1" fill="black"/>')
        rows.append(f'</g><text x="{x}" y="{y+48}" font-size="3.6">ID {k}   +X &#8594;</text>')
    rows.extend(['<path d="M55 253h100 M55 250v6 M155 250v6" stroke="black" stroke-width=".18"/>',
                 '<text x="90" y="261" font-size="4">100 mm</text>',
                 '<text x="14" y="273" font-size="4">Keep one ID per piece. Bench use only. Remove C03 before motion.</text>',
                 '<text x="14" y="282" font-size="4">4 = released disc   /    7 = second disc    /    do not scale the ID6 slide tag</text></svg>'])
    (HERE/"disc_A4.svg").write_text("\n".join(rows),encoding="utf8")
def cases():
    trials=[("F",None,None,None)]
    trials.extend((f"W{x}",x,None,None) for x in (1020,1050,1120,1240,1320,1360))
    trials.extend((f"P{x}_{dy:+d}",None,x,dy) for x in (1110,1050) for dy in (0,-20,20))
    with (HERE/"matrix.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["plan_id","wall_nominal_mm","target_x_mm","target_y_mm","ideal_to_first_contact_mm",
                    "run_id","mat","panel","wall_height_mm","wall_actual_mm","m4_tagged_g","m7_tagged_g",
                    "id4_z_mm","id7_z_mm","id6_z_mm","rotation_deg","was_stacked","observation","accepted"])
        for name,wall,x,dy in trials:
            first=x-math.sqrt(67**2-dy**2)-950.5 if x else (wall-984 if wall else None)
            w.writerow([name,wall,x,428+dy if dy is not None else None,first]+[""]*14)
if __name__=="__main__":print_sheet();cases()
