"""Local, append-only review directory for a complete explicit run."""

import json
from hashlib import sha256
from pathlib import Path


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def manifest(files):
    if not files or any(
        type(name) is not str
        or not name
        or name in {".", "..", "manifest.json"}
        or any(c in name for c in "/\\:")
        or type(value) is not bytes
        for name, value in files.items()
    ):
        raise ValueError("expected flat, named byte files")
    return encode(
        {
            "schema": "fdpy.review/1",
            "validation": "NOT_ASSIGNED",
            "files": {name: digest(value) for name, value in files.items()},
        }
    )


def publish(directory: Path, files):
    """Only the final manifest marks completion. Return its digest separately."""
    files = dict(files)
    raw = manifest(files)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in [*files.items(), ("manifest.json", raw)]:
        with (directory / name).open("xb") as fp:
            fp.write(value)
    return digest(raw)


def verify(directory: Path, expected: str):
    """Check all siblings using a digest retained outside this directory."""
    paths = list(directory.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError("expected regular files")
    data = {p.name: p.read_bytes() for p in paths}
    raw = data.pop("manifest.json", None)
    if raw is None or digest(raw) != expected or raw != manifest(data):
        raise ValueError("incomplete or mismatched review")
    return data
