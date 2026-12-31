"""Fetch optional simulation data. Never unpickle weights or replace a changed file."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
INDEX = Path(__file__).with_name("research-data.json")
URL = "https://github.com/wangdezhu868-prog/guangdian/releases/download/"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, item):
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path}")


def destination(path):
    parts = path.split("/")
    if parts[:2] != ["strategy_v2", "results"] or any(
        x in {"", ".", ".."} or "\\" in x or ":" in x for x in parts
    ):
        raise ValueError(path)
    out = ROOT.joinpath(*parts)
    if out.resolve() != out or not out.resolve().is_relative_to(ROOT):
        raise ValueError(f"Unexpected redirected path: {path}")
    return out


def restore(item, tag, local=None, check_only=False):
    name = item["name"]
    files = {f["path"]: f for f in item["files"]}
    missing = []
    for key, entry in files.items():
        out = destination(key)
        if out.exists():
            verify(out, entry)
        else:
            missing.append(key)
    if not missing:
        print(f"{name}: all {len(files)} verified")
        return
    if check_only:
        raise FileNotFoundError(f"{name}: {len(missing)} missing, first: {missing[0]}")
    with TemporaryDirectory(prefix="gd-restore-", dir=ROOT) as tmp:
        archive = Path(tmp) / name if local is None else local / name
        if local is None:
            print(f"Downloading {name} ({item['bytes'] / 2**20:.1f} MiB)", flush=True)
            req = Request(URL + tag + "/" + name, headers={"User-Agent": "guangdian-data"})
            with urlopen(req, timeout=120) as src, archive.open("xb") as dst:
                copyfileobj(src, dst, 1024 * 1024)
        verify(archive, item)
        with ZipFile(archive) as pack:
            if len(pack.namelist()) != len(files) or set(pack.namelist()) != set(files):
                raise ValueError(f"Unexpected contents: {name}")
            for key in missing:
                target = destination(key)
                if pack.getinfo(key).file_size != files[key]["bytes"]:
                    raise ValueError(key)
                part = Path(tmp) / "content"
                with pack.open(key) as src, part.open("xb") as dst:
                    copyfileobj(src, dst, 1024 * 1024)
                verify(part, files[key])
                target.parent.mkdir(parents=True, exist_ok=True)
                # Hard link on the same volume prevents overwriting existing work.
                target.hardlink_to(part)
                part.unlink()
    print(f"{name}: restored {len(missing)} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="*", help="Exact package names, with or without .zip")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--all", action="store_true", help="Restore every optional package")
    parser.add_argument("--verify", action="store_true", help="Only check files already on disk")
    parser.add_argument("--from-dir", type=Path, help="Read already downloaded ZIP files")
    args = parser.parse_args()
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in index["packages"]}
    if args.list or not (args.all or args.packages):
        for name, item in packages.items():
            print(f"{name:<36} {item['bytes']/2**20:7.1f} MiB  {len(item['files']):3} files")
        return
    names = list(packages) if args.all else [n.removesuffix(".zip") + ".zip" for n in args.packages]
    for name in names:
        if name not in packages:
            parser.error(f"Unknown package: {name}. See --list.")
    for name in names:
        restore(packages[name], index["tag"], args.from_dir, args.verify)


if __name__ == "__main__":
    main()
