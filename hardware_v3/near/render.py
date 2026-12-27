"""CPU z-buffer rendering of the exported STEP assemblies."""
from geometry import *
sys.path.insert(0,str(ROOT.parent/"mechanical"))
from preview import body
from PIL import Image
from tempfile import TemporaryDirectory

def generate():
    for key in KEYS:
        whole=body(ROOT/(key+"_mounted.step"),1440,1110)
        whole.resize((960,740),Image.Resampling.LANCZOS).save(ROOT/(key+"_body.png"))
        bridge=read(ROOT/"step"/(key+".step"))[0]
        sensors=[sensor(name) for name in VARIANTS[key]]
        with TemporaryDirectory() as d:
            path=Path(d)/"subassembly.step"
            cq.Compound.makeCompound([bridge]+sensors).exportStep(str(path))
            detail=body(path,860,1060)
            detail.resize((430,530),Image.Resampling.LANCZOS).save(ROOT/(key+"_detail.png"))

if __name__=="__main__":generate()
