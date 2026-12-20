"""Externally pinned journal with optional mixed reaction records. No solver imports."""

from pathlib import Path

from .accepted_journal import _json, _read, packet_from_envelope, verify_accepted_journal
from .ambient_results import EQUILIBRIUM, _fields, _require, _sha
from .mixed_reactions import MixedReactionPacket

SCHEMA = "fireexchange.ambient-result-archive/0.1"


def sample_path(root, index):
    return root / f"sample-{index:012d}.json"


def check_sidecars(root, count, cap, mixed):
    path = root / "reactions"
    _require(not path.is_symlink() and path.is_dir(), "reaction directory required")
    expected = count if mixed else 0
    seen = 0
    for entry in path.iterdir():
        _require(entry.is_file() and not entry.is_symlink(), "nonregular reaction file")
        seen += 1
    _require(seen == expected, "reaction count mismatch")
    tip = None
    for i in range(expected):
        row, _ = _read(sample_path(root / "journal", i), cap)
        eq = packet_from_envelope(row["equilibrium"])
        side, pin = _read(sample_path(path, i), cap)
        _fields(side, "previous_sha256 reaction")
        _require(side["previous_sha256"] == tip, "reaction lineage mismatch")
        value = side["reaction"]
        _fields(value, "body sha256 equilibrium_sha256")
        MixedReactionPacket.from_json(eq, _json(value), expected_sha256=value["sha256"])
        tip = pin
    return tip


def check_archive_layout(root, *, sealed):
    """Apply the same exclusive-directory contract before sealing and reading."""
    expected = {"journal", "reactions"}
    if sealed:
        expected.add("seal.json")
    entries = list(root.iterdir())
    _require(
        {p.name for p in entries} == expected
        and all(
            not p.is_symlink()
            and not getattr(p, "is_junction", lambda: False)()
            and (p.is_file() if p.name == "seal.json" else p.is_dir())
            for p in entries
        ),
        "unexpected archive contents",
    )


def verify_archive(directory, *, expected_sha256, max_record_bytes=16 * 1024**2):
    """Requires stable exclusive input and an independently supplied seal."""
    _sha(expected_sha256)
    root = Path(directory)
    _require(type(max_record_bytes) is int and max_record_bytes > 0, "invalid budget")
    check_archive_layout(root, sealed=True)
    seal, pin = _read(root / "seal.json", max_record_bytes)
    _require(pin == expected_sha256, "archive pin mismatch")
    _fields(seal, "schema terminal_sha256 reaction_tip_sha256")
    _require(seal["schema"] == SCHEMA, "unknown archive schema")
    summary = verify_accepted_journal(
        root / "journal",
        expected_terminal_sha256=seal["terminal_sha256"],
        max_record_bytes=max_record_bytes,
    )
    mixed = summary["result_schema"] == EQUILIBRIUM
    tip = check_sidecars(root, summary["count"], max_record_bytes, mixed)
    _require(tip == seal["reaction_tip_sha256"], "reaction tip mismatch")
    return dict(summary, reaction_count=summary["count"] if mixed else 0, archive_sha256=pin)
