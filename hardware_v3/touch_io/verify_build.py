"""Optional independent KiCad file parser and MicroPython bytecode check, no hardware."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from kiutils.board import Board

HERE=Path(__file__).parent


def verify():
    stats=[]
    for name in ("head","carrier"):
        base=HERE/"boards"/name
        path=base.with_suffix(".kicad_pcb")
        board=Board().from_file(str(path))
        loaded=[]
        for fp in board.footprints:
            for pad in fp.pads:
                if pad.type=="np_thru_hole":continue
                net=pad.net.name if pad.net is not None else ""
                loaded.append((net,round(fp.position.X+pad.position.X,3),
                     round(fp.position.Y+pad.position.Y,3),round(pad.size.X,3),round(pad.size.Y,3)))
        with (base.parent/(name+"_pins.csv")).open(encoding="ascii",newline="") as f:
            expected=[(r["net"],*(round(float(r[k]),3) for k in ("x_mm","y_mm","pad_w","pad_h")))
                      for r in csv.DictReader(f)]
        if sorted(expected)!=sorted(loaded): raise ValueError("pad or net mismatch "+name)
        stats.append(dict(name=name,footprints_with_mounts=len(board.footprints),
                pads_checked=len(loaded),traces=len(board.traceItems),
                sha256=sha256(path.read_bytes()).hexdigest()))
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--compiler",default="mpy-cross")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    compiler=subprocess.check_output([args.compiler,"--version"],text=True).strip()
    results=verify()
    with TemporaryDirectory() as f:
        filename=Path(f)/"pico_main.mpy"
        subprocess.run([args.compiler,"-march=armv6m","-s","pico_main.py","-o",str(filename),
                        str(HERE/"pico_main.py")],check=True)
        results.append(dict(compiler=compiler,target="armv6m",bytes=filename.stat().st_size,
                     source_sha256=sha256((HERE/"pico_main.py").read_bytes()).hexdigest()))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(results,f,indent=2)
        f.write("\n")
    print(results)
