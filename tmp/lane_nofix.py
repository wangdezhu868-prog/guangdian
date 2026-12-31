import json
from rival_vision import cross_nofix as n
path=n.ROOT/"nofix.json"
old=json.loads(path.read_bytes())
new=n.report()
for row in old["baseline"].values():
    assert row["rest_ms"] is None
    row["rest_ms"]=1565
assert old==new
tmp=path.with_suffix(".part")
n.r.drive.c.write(tmp,new,False)
assert json.loads(tmp.read_bytes())==new
tmp.replace(path)
print("two baseline rest_ms fields confirmed and corrected")
