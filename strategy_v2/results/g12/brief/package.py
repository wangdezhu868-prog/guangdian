"""Package CPU-viewable evidence only. Does not include original simulation dependencies."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
from hashlib import sha256
import json
import tempfile
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
files=["README.md","review.html","plan.json","report.json","detail.json","pairs.csv",
       "choices.npz","verified.json","geometry.json","main_A.json","main_B.json","random_A.json","random_B.json"]
files+=["brief/"+k for k in ("prior.json","prior.py","view.py","test_view.py","package.py","recount.py")]
if __name__=="__main__":
    content={k:(ROOT/k).read_bytes() for k in files}
    content["SHA256.json"]=json.dumps({k:sha256(v).hexdigest() for k,v in content.items()},indent=2).encode()
    path=ROOT/"g12_offline.zip"
    with ZipFile(path,"w") as z:
        for key,value in sorted(content.items()):
            z.writestr(ZipInfo(key),value,compress_type=ZIP_DEFLATED)
    with ZipFile(path) as z,tempfile.TemporaryDirectory() as folder:
        z.extractall(folder)
        subprocess.run([sys.executable,"-B","-I","brief/recount.py"],cwd=folder,check=True)
    print(path,path.stat().st_size,sha256(path.read_bytes()).hexdigest())
