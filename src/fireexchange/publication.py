"""Local filesystem, exclusive writer. Windows guarantees visibility, not crash durability."""

import os
import tempfile
from hashlib import sha256
from pathlib import Path


def sync_directory(path):
    if os.name == "nt":
        # Python exposes no equivalent to POSIX fsync on a directory here.
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_file(temp, final):
    # Same directory only. Both primitives fail on an existing destination.
    if os.name == "nt":
        os.rename(temp, final)
    elif os.name == "posix":
        os.link(temp, final)
    else:
        raise OSError("unsupported publication filesystem")


def publish_bytes(path, data, cap):
    path = Path(path)
    if type(data) is not bytes or type(cap) is not int or not 0 < len(data) <= cap:
        raise ValueError("invalid or over-budget journal record")
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        commit_file(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
        sync_directory(path.parent)
    return sha256(data).hexdigest()
