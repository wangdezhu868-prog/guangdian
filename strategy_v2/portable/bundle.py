"""Resolve current relative model paths and the original Windows V2 archive."""
from pathlib import Path, PureWindowsPath


def resolve_member_path(bundle_path: str | Path, entry: dict, field: str) -> Path:
    """Keep the member directory so distinct policy_best files cannot alias."""
    root = Path(bundle_path).resolve().parent
    raw = entry[field]
    path = Path(raw.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(raw).is_absolute():
        # The original bundles recorded E:/.../results/{psro_league,ppo_generalist}.
        # Prefer the sibling results tree when the deployable package has moved.
        if path.parent.parent.name == "psro_league":
            local = root / path.parent.name / path.name
        elif path.parent.name == "ppo_generalist":
            local = root.parent / path.parent.name / path.name
        else:
            local = path
        if local.is_file():
            return local
    else:
        path = root / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing {field} for {entry['name']} in {bundle_path}: {raw}")
    return path.resolve()
