"""Share the physical parts and paper templates without the project environment."""
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import re
from .matrix import ROOT


def build():
    body=(ROOT/"README.md").read_text(encoding="utf8").split("## 为什么 99")[0]
    body=re.sub(r"\[([^\]]+)\]\(\.\./[^)]+\)",r"\1",body)
    body+="\n本小包仅供打印与定位。光路、采集和 G11 分析请见完整项目 hardware_v3/gap100 及 gap100_io。\n"
    files={f.name:f.read_bytes() for f in ROOT.iterdir() if f.suffix in (".step",".3mf",".pdf",".png")
             or f.name in ("BOM.csv","cases.csv","inspection.json","plate.json")}
    for sub in ("step","stl"):
        files.update({sub+"/"+f.name:f.read_bytes() for f in (ROOT/sub).iterdir() if f.is_file()})
    files["README.md"]=body.encode()
    name=ROOT/"print_pack.zip"
    with ZipFile(name,"w",ZIP_DEFLATED) as arc:
        for key in sorted(files):arc.writestr(key,files[key])
    with ZipFile(name) as arc:
        assert arc.testzip() is None and all(arc.read(k)==v for k,v in files.items())
    print(len(files),name.stat().st_size,sha256(name.read_bytes()).hexdigest())


if __name__=="__main__":build()
