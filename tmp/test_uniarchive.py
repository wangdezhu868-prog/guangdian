"""Offline V2 export checks. Run python -B tmp/test_uniarchive.py from project root."""
import base64
import gzip
import hashlib
import json
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .uniarchive import export
else:
    from uniarchive import export


def check(source, path):
    """Compare every file and every device attribute with its input; resolve library IDs."""
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert len(set(archive.namelist())) == len(archive.namelist())
        meta = json.loads(archive.read("project.json"))
        files = {i: archive.read(i) for i in archive.namelist() if not i.endswith("/") and i != "project.json"}
    for b in meta["boards"].values():
        assert b["schematic"] in meta["schematics"]
        if "pcb" in b:
            assert b["pcb"] in meta["pcbs"]
    pages = {f"SHEET/{sid}/{s['id']}.esch": s["uuid"]
             for sid, group in meta["schematics"].items() for s in group["sheets"]}
    index = {"Symbol": "symbols", "Footprint": "footprints", "Device": "devices"}
    expected = {}
    with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for uid, kind, data in db.execute("SELECT uuid, docType, dataStr FROM components"):
            assert uid in meta["footprints" if kind == 4 else "symbols"]
            expected[f"FOOTPRINT/{uid}.efoo" if kind == 4 else f"SYMBOL/{uid}.esym"] = data
        for uid, kind, sid, num, data in db.execute("SELECT uuid,docType,schematic_uuid,sheet_id,dataStr FROM documents"):
            filename = f"PCB/{uid}.epcb" if kind == 3 else f"SHEET/{sid}/{num}.esch"
            assert (uid in meta["pcbs"]) if kind == 3 else pages[filename] == uid
            expected[filename] = data
        for h, data in db.execute("SELECT hash,dataStr FROM resources"):
            expected["BLOB/" + base64.b64encode(h.encode()).decode() + ".eblob"] = data
        assert set(meta["devices"]) == {u for u, in db.execute("SELECT uuid FROM devices")}
        source_attrs = set(db.execute("SELECT device_uuid,key,value FROM attributes"))
        assert source_attrs == {(u,k,v) for u,d in meta["devices"].items() for k,v in d["attributes"].items()}
    assert set(files) == set(expected)
    refs = rows = 0
    for filename, raw in files.items():
        value = expected[filename]
        plain = gzip.decompress(base64.b64decode(value[6:])) if value.startswith("base64") else value.encode()
        assert raw == plain, filename
        for line in raw.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rows += 1
            if filename.endswith((".esch", ".epcb")) and item and item[0] == "ATTR":
                key, ref = item[3:5] if filename.endswith(".esch") else item[7:9]
                if key in index and ref:
                    assert ref in meta[index[key]], (filename, key, ref)
                    refs += 1
    return len(files), rows, refs, len(source_attrs)


def test_export():
    folder = Path("output/小车驱动板开源参考")
    source = folder / "01-F407-AT8236/电赛.eprj"
    before = hashlib.sha256(source.read_bytes()).digest()
    with TemporaryDirectory(dir="tmp") as t:
        path = export(source, Path(t) / "电赛.epro")
        print("files, records, component refs, device attributes:", check(source, path))
        with zipfile.ZipFile(path) as made, zipfile.ZipFile(next(folder.glob("02*/hardware/PCB/*.epro"))) as sample:
            a, b = [json.loads(z.read("project.json")) for z in (made, sample)]
            assert a.keys() == b.keys()
            for group in ("symbols", "footprints", "schematics", "devices", "boards"):
                assert next(iter(a[group].values())).keys() == next(iter(b[group].values())).keys()
            assert {n.split("/")[0] for n in made.namelist()} == {n.split("/")[0] for n in sample.namelist()}
        digest = hashlib.sha256(path.read_bytes()).digest()
        assert hashlib.sha256(export(source, path).read_bytes()).digest() == digest
    assert hashlib.sha256(source.read_bytes()).digest() == before


if __name__ == "__main__":
    test_export()
