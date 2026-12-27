"""Read-only verification of the exact firmware variant referenced in this kit."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import re
from .ingest import ROOT


def one(members):
    entries=list(members)
    if len(entries)!=1:raise ValueError("expected exactly one matching factory archive/file")
    return entries[0]


def evidence(folder):
    base=one(Path(folder).glob("1.Mini*"))
    d=one(base.rglob("Mini*2023.04.21*GMR*.zip"))
    r=one(base.rglob("humble-src-2023-12-29.zip"))
    tests=[(d,"/usartx.c",("RATE_20_HZ","Flag_Stop==0","Gyroscope.Z_data=gyro[2]",
                            "Gyroscope.Z_data=0","Z_speed=((-MOTOR_A.Encoder")),
           (d,"/MPU6050.c",("RATE_100_HZ","setFullScaleGyroRange(MPU6050_GYRO_FS_500)",
                             "gyro[2]=Original_gyro[2]-Deviation_gyro[2]")),
           (d,"/system.h",("#defineCONTROL_DELAY1000",)),
           (r,"/wheeltec_robot.h",("#defineGYROSCOPE_RATIO0.00026644f",))]
    for archive,suffix,needles in tests:
        with ZipFile(archive) as z:
            src=z.read(one(s for s in z.namelist() if s.lower().endswith(suffix.lower())))
        # Only match ASCII source before // comments. No extraction or firmware execution.
        lines=[re.sub(r"\s+","",v.split("//")[0]) for v in src.decode("ascii",errors="ignore").splitlines()]
        for token in needles:
            if not any(token in line for line in lines):raise ValueError("different factory revision: "+suffix)
        yield archive.name,suffix,sha256(src).hexdigest(),[next(j for j,l in enumerate(lines,1) if k in l) for k in needles]


if __name__=="__main__":
    for item in evidence(ROOT.parents[1]):print(*item)
