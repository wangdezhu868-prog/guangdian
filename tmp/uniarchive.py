"""Export a closed, single-project EasyEDA Pro V2 .eprj to a portable .epro.

For the F407 board family. Keep the original document, library and sheet IDs.
See https://github.com/easyeda/easyeda-file-format-v2/tree/main/docs/en/general
"""
import base64
import gzip
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def _data(row):
    raw = row["dataStr"]
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if raw.startswith(b"base64"):
        raw = gzip.decompress(base64.b64decode(raw[6:]))
    if not raw.startswith(b'["DOCTYPE",'):
        raise ValueError("Unsupported V2 document encoding")
    return raw


def export(project_path, out_epro_path):
    """Read a V2 SQLite file without modifying it. Return the output Path."""
    source, out = Path(project_path).resolve(), Path(out_epro_path)
    if source.suffix.lower() != ".eprj" or out.suffix.lower() != ".epro":
        raise ValueError("Expected .eprj input and .epro output")
    if out.exists() and source.samefile(out):
        raise ValueError("Output must not overwrite the source")
    if any(Path(str(source) + ext).exists() for ext in ("-wal", "-journal")):
        raise ValueError("Close the project before exporting")
    files = {name + "/": b"" for name in "BLOB FONT SYMBOL FOOTPRINT INSTANCE SHEET PCB POUR PANEL".split()}
    meta = {k: {} for k in "config boards devices symbols footprints schematics pcbs panels".split()}
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for table in ("coppers", "texts", "block_symbol_attributes"):
            if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                raise ValueError(f"Separate {table} records not supported")
        project, = db.execute("SELECT * FROM projects")
        meta["config"] = dict(title=project["name"], cbbProject=bool(project["cbb_project"]))
        if project["default_sheet"]:
            meta["config"]["defaultSheet"] = project["default_sheet"]
        for b in json.loads(project["boards"] or "[]"):
            meta["boards"][b["name"]] = dict(schematic=b["sch"], **({"pcb": b["pcb"]} if b.get("pcb") else {}))
        for r in db.execute("SELECT * FROM resources"):
            key = base64.b64encode(r["hash"].encode()).decode()
            files[f"BLOB/{key}.eblob"] = _data(r)
        for r in db.execute("SELECT * FROM components"):
            uid, kind = r["uuid"], r["docType"]
            group, filename = ("footprints", f"FOOTPRINT/{uid}.efoo") if kind == 4 else ("symbols", f"SYMBOL/{uid}.esym")
            title = r["display_title"] or r["title"]
            meta[group][uid] = dict(uuid=uid, title=title, display_title=title, docType=kind, type=kind,
                                    description=r["description"], desc=r["description"], source=r["source"], version=r["version"])
            files[filename] = _data(r)
        for r in db.execute("SELECT * FROM devices"):
            uid = r["uuid"]
            device = {k: r[k] for k in ("uuid", "description", "source", "version", "symbol_type", "footprint_type")}
            device.update(title=r["display_title"] or r["title"], images=[r["images"]] if r["images"] else None,
                          tag={"child_tag": [], "parent_tag": []}, attributes={})
            meta["devices"][uid] = device
        for uid, key, value in db.execute("SELECT device_uuid, key, value FROM attributes"):
            meta["devices"][uid]["attributes"][key] = value
        sheets = {}
        for r in db.execute("SELECT * FROM schematics"):
            sheets[r["uuid"]] = {}
            meta["schematics"][r["uuid"]] = dict(name=r["display_name"] or r["name"], sheets=[])
            files[f"SHEET/{r['uuid']}/"] = b""
        for r in db.execute("SELECT * FROM documents"):
            uid, title = r["uuid"], r["display_title"] or r["title"]
            if r["docType"] == 1:
                sid, num = r["schematic_uuid"], r["sheet_id"]
                sheets[sid][uid] = dict(uuid=uid, id=num, name=title, display_title=title)
                filename = f"SHEET/{sid}/{num}.esch"
            elif r["docType"] == 3:
                meta["pcbs"][uid] = title
                filename = f"PCB/{uid}.epcb"
            else:
                raise ValueError(f"Unknown document type for {title}")
            if filename in files:
                raise ValueError(f"Duplicate document path {filename}")
            files[filename] = _data(r)
        for sid, order in db.execute("SELECT uuid, sort FROM schematics"):
            # V2 sort strings may contain stale and duplicate IDs. Never renumber sheets.
            ids = dict.fromkeys((order or "").split(",") + list(sheets[sid]))
            meta["schematics"][sid]["sheets"] = [sheets[sid][i] for i in ids if i in sheets[sid]]
    files["project.json"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "w") as archive:
        for name, body in files.items():
            if ".." in name.split("/") or "\\" in name:
                raise ValueError(f"Invalid path {name}")
            archive.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return out
