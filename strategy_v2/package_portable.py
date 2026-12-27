"""Make a relocatable control-only release. No training imports or absolute paths."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from strategy_v2.portable.bundle import resolve_member_path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "results" / "psro_league" / "bpr_bundle.json"


def build(out: Path, bundle: Path = DEFAULT, *, gold_model: Path | None = None,
          guard_dir: Path | None = None):
    spec = json.loads(bundle.read_text("utf8"))
    sources = [
        ROOT / "__init__.py", ROOT / "portable_runtime.py",
        *sorted((ROOT / "portable").glob("*.py")),
        ROOT.parent / "vision" / "tracking.py",
        ROOT.parent / "vision_net" / "sample_plan_input.json",
    ]
    files = {p.relative_to(ROOT.parent).as_posix(): p.read_bytes() for p in sources}
    files["vision/__init__.py"] = b""
    files["requirements.txt"] = b"numpy\nonnxruntime\n"
    files["README.md"] = (ROOT / "VISION_DEPLOY_NOTES.md").read_bytes()
    if guard_dir is not None:
        from strategy_v2.exit_gates import validate
        spec_bytes = (guard_dir / "weights.json").read_bytes()
        selection = json.loads((guard_dir / "selection.json").read_text("utf8"))
        validate(selection["gate"], json.loads(spec_bytes))
        if (hashlib.sha256(spec_bytes).hexdigest() != selection["weights_sha256"] or
                hashlib.sha256((ROOT / "exit_gates.py").read_bytes()).hexdigest() != selection["code"]["exit_gates"]):
            raise ValueError("Guard parameters or inference code changed after selection")
        for name in ("exit_live.py", "exit_gates.py"):
            files["strategy_v2/" + name] = (ROOT / name).read_bytes()
        files["models/guard.json"] = spec_bytes
        files["guard_selection.json"] = (guard_dir / "selection.json").read_bytes()
        trail = guard_dir / "trail"
        if (trail / "selection.json").exists():
            extra = json.loads((trail / "selection.json").read_text("utf8"))
            params = (trail / "weights.json").read_bytes()
            validate(extra["gate"], json.loads(params))
            if (hashlib.sha256(params).hexdigest() != extra["weights_sha256"] or
                    extra["code"]["exit_gates"] != selection["code"]["exit_gates"]):
                raise ValueError("Trailing model does not match its selection or inference code")
            files["models/trailing.json"] = params
            files["trailing_selection.json"] = (trail / "selection.json").read_bytes()
        files["README.md"] = (ROOT / "DYNAMIC_GUARD.md").read_bytes() + b"\n\n" + files["README.md"]
    if gold_model is not None:
        if gold_model.suffix.lower() != ".onnx":
            raise ValueError("Only an exported gold ONNX policy may be packaged")
        files["models/ppo_gold.onnx"] = gold_model.read_bytes()
    for entry in spec["portfolio_entries"]:
        if entry["kind"] != "nn":
            continue
        path = resolve_member_path(bundle, entry, "onnx_path")
        name = entry["name"]
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid member filename: {name}")
        target = f"models/{name}.onnx"
        if target in files:
            raise ValueError(f"Duplicate policy: {name}")
        files[target] = path.read_bytes()
        entry.pop("path", None)
        entry["onnx_path"] = target
    files["bpr_bundle.json"] = json.dumps(spec, indent=2, allow_nan=False).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(blob).hexdigest()}  {key}\n" for key, blob in sorted(files.items())
    ).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new --out path: {out}")
    with ZipFile(out, "x", ZIP_DEFLATED) as z:
        for key, blob in files.items():
            z.writestr(key, blob)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "strategy_v2_portable.zip")
    parser.add_argument("--bundle", type=Path, default=DEFAULT)
    parser.add_argument("--gold-model", type=Path, help="Include the experimental gold checkpoint as ppo_gold.onnx")
    parser.add_argument("--guard-dir", type=Path, help="Include frozen experimental dynamic guard gates")
    args = parser.parse_args()
    print(build(args.out, args.bundle, gold_model=args.gold_model, guard_dir=args.guard_dir))
