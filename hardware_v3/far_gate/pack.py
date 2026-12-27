"""Reuse the project's 3MF writer and lib3mf readback. No other kit is rewritten."""
from pathlib import Path
import sys
import importlib.util
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]/"tmp"/"pulse_3mf_check"))
path=HERE.parent/"tactile_fit"/"plate.py"
spec=importlib.util.spec_from_file_location("far_gate_plate",path)
plate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(plate)
if __name__=="__main__":
    plate.HERE=HERE
    plate.SOURCES=HERE/"stl"
    plate.OUT=HERE/"gate.3mf"
    plate.LAYOUT=[("F01",11,11),("F01",87,11),("F02",164,11),
                  ("F03",11,89),("F04",11,118),("F04",87,118)]
    info=plate.build()
    with ZipFile(plate.OUT) as files:
        parts={k:files.read(k) for k in files.namelist()}
    parts["3D/3dmodel.model"]=parts["3D/3dmodel.model"].replace(
        b"Mini 294 front A sensor fixture",b"Mini 294 far gate contrast and occlusion test")
    with ZipFile(plate.OUT,"w",ZIP_DEFLATED) as files:
        for k,v in parts.items():files.writestr(k,v)
    info["sha"]=sha256(plate.OUT.read_bytes()).hexdigest()
    plate.check(info)
