"""Build two identical R01 plates, and a dimensioned panel with actual ArUco IDs."""
import hashlib,importlib.util,json,os,sys,subprocess
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=Path(__file__).resolve().parent
GRID={7:['000000','011000','001000','011110','000100','000000'],
      8:['000000','011110','011100','011010','010100','000000']}
PDF=ROOT/'output/pdf/R01_A4.pdf'

def pack():
    sys.path.append(str(ROOT.parents[1]/'tmp/pulse_3mf_check'))
    import lib3mf
    spec=importlib.util.spec_from_file_location('reverse_plate',ROOT.parent/'tactile_fit/plate.py')
    plate=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plate)
    dest=ROOT/'R01.3mf'
    plate.HERE=plate.SOURCES=ROOT
    plate.OUT=dest
    plate.LAYOUT=[('R01',64,40),('R01',116,40)]
    stats=plate.build()
    with ZipFile(dest) as z:items={k:z.read(k) for k in z.namelist()}
    name='3D/3dmodel.model'
    items[name]=items[name].replace(b'Mini 294 front A sensor fixture',b'Mini R01 diagonal plate pair')
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for k,v in items.items():z.writestr(k,v)
    w=lib3mf.get_wrapper()
    m=w.CreateModel()
    r=m.QueryReader('3mf')
    r.SetStrictModeActive(True)
    r.ReadFromFile(str(dest))
    assert r.GetWarningCount()==0
    meshes=m.GetMeshObjects()
    it=m.GetBuildItems()
    for x in (64,116):
        assert meshes.MoveNext() and it.MoveNext()
        ob=meshes.GetCurrentMeshObject()
        assert ob.IsValid() and ob.IsManifoldAndOriented()
        bounds=it.GetCurrent().GetOutbox()
        assert np.allclose(np.stack([bounds.MinCoordinate,bounds.MaxCoordinate]),[[x,40,0],[x+40,179,2.4]])
    assert not meshes.MoveNext() and not it.MoveNext()
    stats.update(sha=hashlib.sha256(dest.read_bytes()).hexdigest(),bed_mm=[220,220],min_gap_mm=12.,
                 strict=True,warnings=0)
    (ROOT/'plate.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
    print(stats)

def sheet():
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from pypdf import PdfReader
    from ..heading_jig import sheets as g
    from ..heading_jig.sheets import text,line,cross,rect,NAVY,BLUE,TEAL,ORANGE,LINE,WHITE,PALE
    for name,file in [('Regular','Deng.ttf'),('Demi','Dengb.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path(os.environ.get('HEADING_FONT_DIR','C:/Windows/Fonts'))/file)))
    PDF.parent.mkdir(exist_ok=True,parents=True)
    g.a=canvas.Canvas(str(PDF),pagesize=(297*mm,210*mm),invariant=1)
    a=g.a
    a.setTitle('R01 / M294')
    a.scale(mm,mm)
    text(13,194,'换向时复核车心    /    顶板双标',6,NAVY,True)
    text(284,194,'M294      R01    /    1 : 1',4,TEAL,True,'right')
    text(13,185,'A4 横向   100% 原尺寸打印    |    黑边 30 mm、裁切 40 mm。两张箭头均对车头，8 号板旋转后再贴标。',3.4,TEAL,True)
    line(13,180,284,180,TEAL,.42)
    for k,x in ((7,16),(8,80)):
        y=116
        text(x,y+47,'ID '+str(k)+'   /   '+('右前' if k==7 else '左后'),4.2,NAVY,True)
        for i,row in enumerate(GRID[k]):
            for j,col in enumerate(row):
                if col=='0':
                    a.setFillColorRGB(0,0,0)
                    a.rect(x+5+j*5,y+5+(5-i)*5,5,5,stroke=0,fill=1)
        for u in (0,40):
            for v in (0,40):cross(x+u,y+v,LINE)
        line(x,y-8,x+40,y-8,BLUE,.4)
        for sign in (-1,1):line(x+36,y-8+sign*2,x+40,y-8,BLUE,.4)
        text(x+20,y-15,'车头  +X',3.5,BLUE,True,'mid')
    text(155,167,'首件叠图检查  /  7 号姿态',3.8,NAVY,True)
    points=[(135.5,-3),(145.5,-3),(145.5,-83),(146.5,-83),(146.5,-123),(143,-123),
            (143,-142),(129,-142),(129,-123),(106.5,-123),(106.5,-83),(135.5,-83)]
    for (x,y),(u,v) in zip(points,points[1:]+points[:1]):line(88+x,163+y,88+u,163+v,NAVY,.24)
    rect(194.5,40,40,40,PALE,TEAL)
    cross(214.5,60,TEAL)
    text(214.5,66,'ID 7',4.3,TEAL,True,'mid')
    for x,y in ((140.5,-8),(136.,-136.)):
        a.circle(x+88,163+y,1.75,stroke=1,fill=0)
        cross(x+88,163+y)
    text(155,144,'两孔均为 Ø3.5',3.4,LINE,True)
    text(155,135,'孔心相差 4.5 × 128 mm',3.4,LINE,True)
    text(155,126,'贴标面高 142.4 mm',3.4,LINE,True)
    text(155,117,'另量纸胶厚度',3.4,LINE,True)
    text(155,99,'车头朝右  +X',3.4,TEAL,True)
    rect(15,30,61,61,WHITE,LINE)
    for k,x,y in ((4,45.5,60.5),(7,71.7,39.1),(8,19.3,81.9)):
        rect(x-3.7,y-3.7,7.4,7.4,PALE,TEAL)
        text(x,y-1,str(k),3.5,NAVY,True,'mid')
    line(51,60.5,70,60.5,BLUE,.35)
    for d in (-1,1):line(66,60.5+d*2,70,60.5,BLUE,.35)
    text(84,85,'三标俯视示意',3.8,TEAL,True)
    text(84,76,'保留原 ID 4。',3.4,NAVY)
    text(84,67,'本页只裁上方两张。',3.4,NAVY)
    text(84,58,'验证打印误差与成像清晰度。',3.4,NAVY)
    text(84,49,'不遮挡镜头、线束及急停。',3.4,NAVY)
    text(84,40,'仅赛外，拆装时切断动力。',3.4,ORANGE,True)
    for x,y,dx,dy in [(15,17,100,0),(272,36,0,100)]:
        line(x,y,x+dx,y+dy,NAVY,.25)
        for q in (0,1):cross(x+dx*q,y+dy*q,NAVY)
    text(65,20,'100 mm',3,TEAL,True,'mid')
    text(278,86,'100 mm',3,TEAL,True,'mid',90)
    a.showPage()
    a.save()
    pdf=PdfReader(PDF)
    assert len(pdf.pages)==1 and abs(float(pdf.pages[0].mediabox.width)/mm-297.)<.001
    subprocess.run(['pdftoppm','-r','127','-singlefile','-png',str(PDF),str(ROOT/'layout')],check=True)

def verify():
    import cv2
    from hardware_v3.stop.overhead import detector
    image=cv2.imdecode(np.fromfile(str(ROOT/'layout.png'),np.uint8),cv2.IMREAD_GRAYSCALE)
    q,k,_=detector().detectMarkers(image)
    assert sorted(k.ravel())==[7,8]
    for u in q:
        edges=np.linalg.norm(u[0]-np.roll(u[0],1,axis=0),axis=1)
        assert np.all(abs(edges/5-30)<.25)
    print('A4 raw ArUco check',k.ravel())

if __name__=='__main__':
    {'pack':pack,'sheet':sheet,'verify':verify}[sys.argv[1]]()
