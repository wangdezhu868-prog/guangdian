"""Printable dimension templates, mm. Drill only independent sacrificial bench boards."""
from fixtures import ROOT,ANCHOR,MARKERS
from xml.etree import ElementTree as ET

def start(w,h,title):
    global q
    q=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
       '<rect width="100%" height="100%" fill="white"/>','<g fill="#173650" font-family="Arial, sans-serif" font-size="4" stroke-width=".25">']
    txt(13,15,title,6)

def txt(x,y,t,n=4):
    q.append(f'<text x="{x}" y="{y}" font-size="{n}">{t}</text>')

def rect(x,y,w,h):
    q.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#007975"/>')

def line(x,y,x2,y2):
    q.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="#406579"/>')

def pt(x,y,r):
    q.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="#c74711"/>')
    line(x-4,y,x+4,y);line(x,y-4,x,y+4)

def finish(name,x,y):
    line(x,y,x+100,y);line(x,y-3,x,y+3);line(x+100,y-3,x+100,y+3)
    txt(x+32,y-3,"100 mm check")
    body="\n".join(q+["</g></svg>"])
    ET.fromstring(body)
    (ROOT/name).write_text(body,encoding="utf8")

def main():
    start(297,210,"TAL220B   /   C01 and C04 independent bench templates   /   A4 landscape at 100%")
    txt(13,25,"Transfer centres to two separate bench boards. Do not drill the vehicle. Hole symbols represent clearance in printed parts.")
    txt(13,40,"C01    Fixed stop     64 x 72 bolt pattern",5)
    txt(169,40,"C04    Calibration     86 x 84",5)
    rect(15,55,129,94)
    rect(170,50,110,104)
    for x,y in ANCHOR:pt(15+x,102-y,2.8)
    for x in (-44,42):
        for y in (-42,42): pt(226+x,102-y,2.8)
    line(15,102,144,102)
    rect(15,55,1,94)
    rect(200,56,8,92)
    txt(23,98,"+X     -->",4);txt(23,110,"O  centre of contact face",4)
    txt(13,165,"Face x = 0     /     M5 centres x = 54 and 118, y = +/-36")
    txt(170,165,"Upright on left. Rear edge seats at z = 6.")
    txt(13,176,"Assembled top view. Check scale in both directions before transferring. All lengths in mm.")
    finish("bench_A4.svg",99,193)
    start(420,297,"Hand sled   /   marker centres   /   A3 landscape at 100%")
    txt(264,15,"+X right   |   +Y down   |   bench axes only")
    for i,(x,y) in MARKERS.items():
        rect(43+x,32+y,34,34)
        pt(60+x,49+y,1.5)
        txt(47+x,41+y,"ID "+str(i))
    line(60,149,360,149)
    for x in (60,220):
        pt(x+60,149,33.5)
        txt(x+43,145,f"x = {x} mm")
    txt(176,143,"ID 4      +X     --------->",5)
    txt(11,84,"Leave 125 mm clear left of ID 0. The sliding surface must be continuous.")
    txt(11,207,"Use this sheet for layout only. Transfer centres to the actual test surface and remove paper before measuring friction.")
    txt(24,282,"Fixed targets sit on C06. Apply matching paper to all six top faces.")
    finish("marker_layout_A3.svg",292,281)
if __name__=="__main__":main()
