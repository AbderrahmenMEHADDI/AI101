"""Reuse extraction artifacts only from a matching, complete prior snapshot."""
import hashlib
import json
import shutil
from pathlib import Path


def cache_key(source_id, checksum, options):
    value = json.dumps([source_id, checksum, options], sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()


def restore(previous, current, key, preview_dir, asset_dir):
    if previous is None:
        return None
    path = previous / "source_cache" / (key + ".json")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for subdir in (preview_dir, asset_dir):
            relative = subdir.relative_to(current)
            src = previous / relative
            expected = data.get("artifact_files", {}).get(relative.as_posix(), [])
            if any(not (src / name).is_file() for name in expected):
                return None
        for subdir in (preview_dir, asset_dir):
            src = previous / subdir.relative_to(current)
            if src.is_dir():
                shutil.copytree(src, subdir, dirs_exist_ok=True)
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save(current, key, units, assets, preview_dir, asset_dir):
    cache = current / "source_cache"
    cache.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for directory in (preview_dir, asset_dir):
        if directory.is_dir():
            artifacts[directory.relative_to(current).as_posix()] = [p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()]
    (cache / (key + ".json")).write_text(json.dumps({"units": units, "assets": assets, "artifact_files": artifacts}, ensure_ascii=False), encoding="utf-8")
