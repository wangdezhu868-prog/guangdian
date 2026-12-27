"""Repack STL files into a single generic 220 mm bed. Not machine-specific G-code."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import sys,importlib.util
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]/"tmp"/"pulse_3mf_check"))
source=HERE.parent/"tactile_fit"/"plate.py"
spec=importlib.util.spec_from_file_location("hq_plate",source)
plate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(plate)
if __name__=="__main__":
    plate.HERE=HERE
    plate.SOURCES=HERE/"stl"
    plate.OUT=HERE/"hq.3mf"
    plate.LAYOUT=[("H01",11,11),("H02L",11,90),("H02R",108,90),
                  ("H03",151,11),("H04",171,11),("H05",11,130)]
    info=plate.build()
    with ZipFile(plate.OUT) as z:
        files={k:z.read(k) for k in z.namelist()}
    key="3D/3dmodel.model"
    files[key]=files[key].replace(b"Mini 294 front A sensor fixture",b"HQ 16 mm bench - six parts")
    with ZipFile(plate.OUT,"w",ZIP_DEFLATED) as z:
        for k,s in files.items():z.writestr(k,s)
    info["sha"]=sha256(plate.OUT.read_bytes()).hexdigest()
    plate.check(info)
