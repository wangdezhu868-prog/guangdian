"""Broaden the training distribution, keep SIMLI validation and three fonts unseen."""
from .glyph_bank import ROOT,ImageFont,official_faces,VALUES,CHARS,font_face,np
from pathlib import Path
import json
FONTS=("simhei.ttf","simkai.ttf","msyh.ttc","simsun.ttc","Deng.ttf","Dengb.ttf","msjh.ttc",
       "FZYTK.TTF","STKAITI.TTF","STFANGSO.TTF","STSONG.TTF","STXINWEI.TTF","STLITI.TTF",
       "STZHONGS.TTF","STXINGKA.TTF","msyhbd.ttc")
VALID="SIMLI.TTF"
EXCLUDED=("simfang.ttf","SIMYOU.TTF","STXIHEI.TTF")

def main():
    assert not set(EXCLUDED)&set(FONTS)
    folder=ROOT/"cache"
    source=official_faces(next(ROOT.parent.glob("*7709066092906025232.pdf")))
    arrays={}
    skipped=[]
    for mode,names in (("train",FONTS),("validation",(VALID,))):
        faces,labs=[],[]
        for name in names:
            font=ImageFont.truetype("C:/Windows/Fonts/"+name,100)
            missing=bytes(font.getmask(chr(0x10ffff)))
            for t,team in enumerate(("red","white")):
                for i,chars in enumerate(CHARS[team]):
                    for c in chars:
                        glyph=font.getmask(c)
                        if not glyph.getbbox() or bytes(glyph)==missing:
                            skipped.append((name,c))
                            continue
                        for size in ((86,100,112) if mode=="train" else (100,)):
                            faces.append(font_face(c,team,font.font_variant(size=size)))
                            labs.append(t*7+i)
        if mode=="train":
            for t,team in enumerate(("red","white")):
                for i,k in enumerate(VALUES):
                    faces.extend([source[team,k]]*6)
                    labs.extend([t*7+i]*6)
        arrays[mode]=np.stack(faces)
        arrays[mode+"_labels"]=np.array(labs)
    np.savez(folder/"glyph_fonts.npz",**arrays)
    (folder/"glyph_fonts.json").write_text(json.dumps(dict(train=FONTS,val=VALID,excluded=EXCLUDED,
                                            skipped=skipped),indent=2),"utf8")
    print("samples",arrays["train"].shape,"skipped",len(skipped))
if __name__=="__main__":main()
