"""Relocate saved project paths without editing historical metadata."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_ROOTS = ("/home/sujunhang/ego_detection", "/Users/jsu/ego_detection")


def relocate(value, root=PROJECT_ROOT, old_roots=HISTORICAL_ROOTS):
    if isinstance(value, dict):
        return {key: relocate(item, root, old_roots) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, root, old_roots) for item in value]
    if isinstance(value, str):
        external = "/mnt/public/sujunhang/ego_detection/"
        if value.startswith(external):
            return str(root / "outputs/external" / value[len(external):])
        for old in old_roots:
            if value == str(old) or value.startswith(str(old).rstrip("/") + "/"):
                return str(root) + value[len(str(old)):]
    return value


def project_path(value, root=PROJECT_ROOT):
    path = Path(relocate(str(value), root))
    return path if path.is_absolute() else root / path
