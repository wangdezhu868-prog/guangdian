"""Create a portable NumPy replay using only a historical single-car prefix."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from strategy_v2.both294 import ROOT, OUT, Both, digest, decide
from strategy_v2.both294_eval import choices, READ
from strategy_v2.both294_data import inputs


def extract_one():
    # Choose the first shared 105 decision and divergent 111 decision.
    # The archive is the older fixed domain. No final score is ever read.
    path = ROOT/"results/reply294/fixed/data.npz"
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in READ}
    selected = choices(d)
    a, b = selected["both"], selected["both_guard"]
    i = int(np.flatnonzero((a//3 == b//3) & (a != b))[0])
    row = slice(i, i+1)
    arg, ready = inputs({k: v[row] for k, v in d.items()})
    _, q = Both().run(arg, False)
    _, plan = decide(q["both"], ready, False)
    example = dict(side=d["side"][row], first=d["first_act"][row], prior=d["tape"][row, -11:])
    for dest, src, j in (("mid_", "mid_", 0), ("late_", "", 3*(a[i]//3))):
        for key in ("x", "tracks", "stage", "ready"):
            example[dest+key] = d[src+key][row, j]
    np.savez_compressed(OUT/"one_car.npz", **example)
    # The baseline may reach a different 105 parent. Predict its 111
    # recommendation on this exact recorded parent rather than its own.
    from strategy_v2.reserve_backward import restore, infer, design, select
    from strategy_v2.both294_eval import late_inputs
    child, fresh = late_inputs(d, np.array([3*i+a[i]//3]))
    last = select(infer(design(child), restore("late")), fresh)
    expected = [dict(both=int(a[i]//3), both_guard=int(b[i]//3),
                     whole=int(selected["whole"][i]//3), tentative=int(plan[0])),
                dict(both=int(a[i]%3), both_guard=int(b[i]%3), whole=int(last[0]), tentative=None)]
    (OUT/"one_car_expected.json").write_text(json.dumps(expected, indent=2), "utf8")
    return i


BLOCKED = """
import runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
class Deny:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.partition('.')[0] in ('torch','warp','sklearn','onnxruntime','scipy'):
            raise ImportError(fullname)
sys.meta_path.insert(0,Deny())
runpy.run_module('strategy_v2.both294_demo',run_name='__main__')
"""


def build():
    n = extract_one()
    source = ["__init__", "both294", "both294_guard", "both294_demo", "reserve_inputs",
              "flow_features", "reserve_backward", "reserve_tree", "relay_tree", "pulse_data"]
    files = [ROOT/(s+".py") for s in source]
    files.extend(OUT/s for s in ("model.json", "mid.npz", "late.npz", "one_car.npz", "one_car_expected.json"))
    files.extend(ROOT/"results/reserve/model"/s for s in ("back_greedy.npz", "back_late.npz", "back.json"))
    hashes = {file.relative_to(ROOT.parent).as_posix(): digest(file) for file in files}
    zipfile = OUT/"both294_numpy.zip"
    with ZipFile(zipfile, "w", compression=ZIP_DEFLATED) as z:
        for file, name in zip(files, hashes):
            z.write(file, name)
        z.writestr("SHA256SUMS.json", json.dumps(hashes, indent=2))
        z.write(OUT/"使用指南.md", "README.md")
    with TemporaryDirectory(dir=OUT) as temp:
        with ZipFile(zipfile) as z:
            z.extractall(temp)
        result = subprocess.run([sys.executable, "-I", "-B", "-c", BLOCKED], cwd=temp,
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
    summary = dict(sha256=digest(zipfile), bytes=zipfile.stat().st_size,
                   example=f"reply294/fixed/{n}", smoke=result.stdout.splitlines(),
                   disabled=["torch", "warp", "sklearn", "onnxruntime", "scipy"])
    (OUT/"package.json").write_text(json.dumps(summary, indent=2), "utf8")
    print(summary)


if __name__ == "__main__":
    build()
