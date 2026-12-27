"""Minimal isolated NumPy-only package with a real held-out prefix and output check."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
import sys,subprocess
import numpy as np
from strategy_v2.rocket_core import ROOT,OUT,read

CHECK="""from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
for name in ('torch','numba','warp','sklearn','onnxruntime'):
    sys.modules[name]=None
for line in Path('SHA256SUMS').read_text(encoding='utf8').splitlines():
    expected,filename=line.split('  ',1)
    assert sha256(Path(filename).read_bytes()).hexdigest()==expected
from strategy_v2.rocket_core import Style,TICKS
model=Style()
with np.load("example.npz") as data:
    for i,tick in enumerate(TICKS):
        p,delta,expert=model(data['x'][:tick//2+1],tick)
        np.testing.assert_allclose(p,data['expected'][i],atol=1e-9,rtol=0.)
        print(tick,model.roles[p.argmax()],round(delta,6),expert)
"""
README="""# MiniRocket 风格诊断
解压后进入该目录，安装 NumPy，运行 python check.py。程序逐时点复查一局已保存的留出前缀。
在车上保持从比赛开始、间隔 300 毫秒的 32 通道本地观测。调用 Style 实例时传入历史和按 150 毫秒计数的控制时刻。
只支持 TICKS 的七个时点。最后一项是按历史收益表选择的专家名称，未接管运动控制，未验证闭环胜率。
"""


def pack():
    lock=read(OUT/"lock.json")
    files={p.relative_to(ROOT.parent).as_posix():p.read_bytes() for p in
           [ROOT/"rocket_core.py",OUT/"lock.json",*(OUT/k for k in lock["artifacts"])]}
    tmp=BytesIO()
    with np.load(OUT/"holdout.npz") as h,np.load(OUT/"predictions.npz") as p:
        np.savez_compressed(tmp,x=h["x"][0],expected=p["rocket"][0])
    files["example.npz"]=tmp.getvalue()
    files["check.py"]=CHECK.encode("utf8")
    files["README.md"]=README.encode("utf8")
    files["SHA256SUMS"]="".join(f"{sha256(v).hexdigest()}  {k}\n" for k,v in files.items()).encode()
    with TemporaryDirectory(dir=OUT) as td:
        path=Path(td)/"rocket_cpu.zip"
        with ZipFile(path,"w",ZIP_DEFLATED) as z:
            for name,data in files.items():
                z.writestr(name,data)
        with ZipFile(path) as z:
            z.extractall(td)
        subprocess.run([sys.executable,"-I","-B","check.py"],cwd=td,check=True)
        (OUT/"rocket_cpu.zip").write_bytes(path.read_bytes())


if __name__=="__main__":
    pack()
