"""Printable 1:1 rulers and transferable board marks. Geometry, not observations."""
from pathlib import Path
import math,csv,json
DIR=Path(__file__).resolve().parent

def svg_page(positive):
    first=0 if positive else 210
    sign=1 if positive else -1
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210">',
         '<rect width="297" height="210" fill="white"/>']
    def line(x1,y1,x2,y2,col="#20364a",w=.17):
        out.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{col}" stroke-width="{w}" fill="none"/>')
    def text(x,y,s,size=3,anchor="start",color="#16314c"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="sans-serif" text-anchor="{anchor}" fill="{color}">{s}</text>')
    text(29,11,f'M294 / D54     rail strip {first}...{first+210} mm     +X  →     print actual size, 100%',4)
    for i in range(211):
        x=35+i;v=i+first
        h=7 if v%10==0 else 4 if v%5==0 else 2.4
        col="#b53c0d" if v in (0,300,420) else "#17364d"
        line(x,34-h,x,34,col,.26 if v%10==0 else .12)
        if v%10==0:text(x,24,str(v),3,"middle",col)
    line(35,17,245,17);line(35,34,245,34)
    line(35,17,35,34);line(245,17,245,34)
    text(35,40,"Cut the strip above. Join at 210. Put ticks on the edge facing the slide.")
    # Template x=450..650. The center at y=0 is on the paper join.
    x=lambda value:60+(value-450)
    z=lambda y:(199-y if positive else 49-y)
    y0=z(0)
    for gx in (450,480.5,555,650):
        xx=x(gx)
        line(xx,49,xx,199,"#9bb1b8",.12)
        text(xx,47,f"X {gx}",2.6,"middle")
    for y in (49,199):line(60,y,260,y)
    line(60,y0,260,y0,"#b53c0d",.22)
    for y in (0,5,25,30,72,110,120,145):
        yy=z(sign*y)
        xx=x(480.5)
        line(xx-3,yy,xx+3,yy);line(xx,yy-2,xx,yy+2)
        text(76,yy+.9,f"Y {sign*y:+d}",2.8,"end")
        if y==72:
            line(x(555)-3,yy,x(555)+3,yy);line(x(555),yy-3,x(555),yy+3)
            text(x(555)+5,yy+1,f"second row  X555, Y{sign*y:+d}",3)
        if y in (30,110):
            text(xx+6,yy+1,"parallel",2.8,color="#00847d")
    near=z(sign*6)
    line(x(480.5)-1.5,near,x(480.5)+5,near,"#bd440d")
    line(x(480.5)+5,near,x(480.5)+13,z(sign*12),"#bd440d")
    text(x(480.5)+14,z(sign*12)+1,f"Y {sign*6:+d}",2.8,color="#bd440d")
    text(190,65,"+Y left / +X forward",3.3)
    text(190,75,"Transfer centers only.",3.3)
    text(190,83,"Remove paper before sliding.",3.3)
    text(190,93,"ID6 is on the guide shoe.",3.3)
    text(190,101,"Do not stick a code on the piece.",3.3)
    line(139,174,239,174);line(139,170,139,178);line(239,170,239,178)
    text(189,168,"100 mm",3.5,"middle")
    text(189,190,"Y=0 is the orange join. Measure from first rail tick.",3.0,"middle")
    out.append("</svg>")
    return "\n".join(out)

def touch(y,sign,r=33.5):
    # Circular footprint tangent to the finite face. Ignore panel bending and side slip.
    q=sign*y
    off=max(.25-q,0,q-145.85)
    return 147+math.sqrt(r*r-off*off) if off<=r else None

def build():
    for index in (1,2):
        (DIR/f"rail_{index}.svg").write_text(svg_page(index==1),encoding="utf8")
    samples=[]
    for y in (-145,-120,-72,-6,-5,-4,0,4,5,6,25,30,72,110,120,145,154):
        a,b=touch(y,1),touch(y,-1)
        first=max(v for v in (a,b) if v is not None)
        second=abs(a-b) if a is not None and b is not None else None
        samples.append(dict(y_left_mm=y,A_tangent_x_mm=a,B_tangent_x_mm=b,
            slide_first_touch_mm=480.5-first,second_travel_mm=second,
            possible_on_both=second is not None and second<=.55))
    with (DIR/"seam_cases.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(samples[0]))
        w.writeheader();w.writerows(samples)
    trials=[
       ("empty","A","","","",""),
       ("A25","A",480.5,25,"",""),
       ("A72","A",480.5,72,"",""),
       ("A120","A",480.5,120,"",""),
       ("edge","A",480.5,145,"",""),
       ("parallel","A",480.5,30,480.5,110),
       ("serial","A",480.5,72,555.,72),
       ("split","AB",480.5,72,480.5,-72),
       ("seam-6","AB",480.5,-6,"",""),
       ("seam-5","AB",480.5,-5,"",""),
       ("seam0","AB",480.5,0,"",""),
       ("seam+5","AB",480.5,5,"",""),
       ("seam+6","AB",480.5,6,"","")]
    with (DIR/"trial_plan.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["case","panels","initial_x1","initial_y1","initial_x2","initial_y2",
             "run_id","surface","piece_mass_g","stroke_mm","first_contact_mm","actual_dx1_mm",
             "actual_dx2_mm","A_active","B_active","visual_lost","notes"])
        for t in trials:w.writerow([*t]+[""]*11)
if __name__=="__main__":build()
