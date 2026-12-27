"""Generate training masks using existing project templates and the supplied PDF."""
import numpy as np
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"vision"))
from build_templates import official_faces,font_face,CHARS
from detect import VALUES
from PIL import ImageFont

def bank():
    dst=ROOT/"cache"
    dst.mkdir(exist_ok=True)
    pdf=next(ROOT.parent.glob("*7709066092906025232.pdf"))
    source=official_faces(pdf)
    groups={}
    fonts={k:ImageFont.truetype("C:/Windows/Fonts/"+k,100) for k in
            ("simhei.ttf","simkai.ttf","msyh.ttc","simsun.ttc","SIMLI.TTF")}
    for mode in ("train","validation"):
        faces,labels=[],[]
        for ti,team in enumerate(("red","white")):
            for i,(kind,chars) in enumerate(zip(VALUES,CHARS[team])):
                for k,font in fonts.items():
                    if (mode=="validation")!=(k=="SIMLI.TTF"):continue
                    for c in chars:
                        labels.append(i+7*ti)
                        faces.append(font_face(c,team,font))
                if mode=="train":
                    labels.extend([i+7*ti]*2)
                    faces.extend([source[(team,kind)]]*2)
        groups[mode]=np.stack(faces)
        groups[mode+"_labels"]=np.array(labels)
    np.savez(dst/"glyph_bank.npz",**groups)
    print({k:v.shape for k,v in groups.items()})

if __name__=="__main__":bank()
