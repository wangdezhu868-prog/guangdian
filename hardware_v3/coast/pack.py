"""Prepare one 220 mm print bed with six independent parts; strict lib3mf readback."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"tactile_fit"))
if (HERE.parents[1]/"tmp"/"pulse_3mf_check"/"lib3mf").is_dir():
    sys.path.append(str(HERE.parents[1]/"tmp"/"pulse_3mf_check"))
import plate
LAYOUT=[("C02",11,11),("C02",11,61),("C02",11,111),
        ("C01",16,163),("C03",120,11),("C04",120,110)]
if __name__=="__main__":
    plate.HERE=HERE
    plate.SOURCES=HERE/"stl"
    plate.OUT=HERE/"coast.3mf"
    plate.LAYOUT=LAYOUT
    plate.check(plate.build())
