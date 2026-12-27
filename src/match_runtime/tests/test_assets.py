"""Read-only Git index, working-tree and pinned inference asset preflight."""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess


ROOT = Path(__file__).resolve().parents[3]
LIMIT = 50_000_000
MODELS = {
    "vision_net/xiangqi11n.onnx": "09eeb56b5416068dada392eb3fecc4d19ca9daacf0c388b03ff20a2117ad751a",
    "rival_vision/results/quality/model/foot.onnx": "08cf46290c370caff35ae90adc5ceb8e75516613b3c18a3696be9ecccbcce8d6",
    "rival_vision/results/edge/model/edge.onnx": "b18b439baa5c7d0d4bf8cbc13b512d67e15f71972d5acb052e807a467c4cb0dc",
}


def git(*args, data=None):
    return subprocess.run(["git","--no-optional-locks",*args],cwd=ROOT,input=data,
                          env=dict(os.environ,GIT_NO_LAZY_FETCH="1",GIT_TERMINAL_PROMPT="0"),
                          check=True,capture_output=True,timeout=60).stdout


def test_index_and_visible_files_under_limit():
    # Inspect the actual blob sizes, including a staged blob later replaced
    # by a smaller working-tree file. Pass object IDs rather than user paths.
    indexed = {}
    for entry in git("ls-files","--stage","-z").split(b"\0"):
        if not entry:
            continue
        meta,name = entry.split(b"\t",1)
        mode,oid,stage = meta.split()
        assert stage==b"0", "unmerged path "+os.fsdecode(name)
        if mode != b"160000":
            indexed[os.fsdecode(name)] = oid
    assert indexed, "expected an existing project index"
    sizes = git("cat-file","--batch-check=%(objecttype) %(objectsize)",
                data=b"".join(oid+b"\n" for oid in indexed.values())).splitlines()
    large = []
    for path,row in zip(indexed,sizes,strict=True):
        kind,size = row.split()
        assert kind==b"blob", "missing index object "+path
        if int(size)>LIMIT:
            large.append(("index",path,int(size)))
    visible = set(indexed)
    visible.update(os.fsdecode(r) for r in git("ls-files","--others","--exclude-standard","-z").split(b"\0") if r)
    for name in sorted(visible):
        try:
            info = (ROOT/name).lstat()
        except FileNotFoundError:
            continue  # A tracked deletion was already checked in the index.
        if stat.S_ISREG(info.st_mode) and info.st_size>LIMIT:
            large.append(("worktree",name,info.st_size))
    assert not large, f"files above {LIMIT} bytes\n"+"\n".join(map(str,large))


def test_model_files():
    # Perception tests exercise actual ONNX inference. Avoid a second
    # native inference session in this metadata-only preflight.
    for name,expected in MODELS.items():
        path = ROOT/name
        assert path.is_file() and 0<path.stat().st_size<=LIMIT, "missing or unexpected model "+name
        assert sha256(path.read_bytes()).hexdigest()==expected, "model mismatch "+name
    for model,key in (("quality","foot.onnx"),("edge","edge.onnx")):
        folder = ROOT/"rival_vision/results"/model/"model"
        fit = json.loads((folder/"fit.json").read_bytes())
        expected = MODELS[f"rival_vision/results/{model}/model/{key}"]
        if model=="quality":
            assert fit["hashes"][key]==expected
            assert json.loads((folder/"threshold.json").read_bytes())["model"]==expected
        else:
            assert fit["onnx"]==expected


if __name__=="__main__":
    test_index_and_visible_files_under_limit()
    test_model_files()
    print("Checked index blobs, visible worktree files and three ONNX model digests")
