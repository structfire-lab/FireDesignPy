"""Installed R43 session bridge. Requires the ambient extra and an exclusive directory."""

import json
from pathlib import Path
from threading import RLock

from fireexchange.accepted_journal import SCHEMA, _json, check_sample, verify_prefix
from fireexchange.ambient_results import (
    EQUILIBRIUM,
    SPATIAL_EQUILIBRIUM,
    SPATIAL_RIGID_EQUILIBRIUM,
    AmbientResultPacket,
    _require,
    _text,
)
from fireexchange.mixed_reactions import MixedReactionPacket
from fireexchange.publication import publish_bytes, sync_directory
from fireexchange.result_archive import SCHEMA as ARCHIVE
from fireexchange.result_archive import check_archive_layout, check_sidecars, sample_path
from structdesignpy.solvers.ambient_session import AmbientSession
from structdesignpy.solvers.mixed import MixedAmbientSession


def publish(path, obj, cap):
    return publish_bytes(path, _json(obj) + b"\n", cap)


class CommonAmbientRecorder:
    """Exclusive fresh directory, actual current next root only; research."""

    def __init__(self, session, directory, *, run_id, max_record_bytes=16 * 1024**2):
        _text(run_id)
        _require(
            type(max_record_bytes) is int and max_record_bytes > 0,
            'positive record budget required',
        )
        if type(session) is AmbientSession:
            _require(session._run_id == run_id, 'session run identity mismatch')
            schema = SPATIAL_RIGID_EQUILIBRIUM if session._model._bindings else SPATIAL_EQUILIBRIUM
        elif type(session) is MixedAmbientSession:
            schema = EQUILIBRIUM
        else:
            raise ValueError('exact installed ambient session required')
        self._session, self._root = session, Path(directory).absolute()
        self._directory = self._root / 'journal'
        self._side_tip = None
        self._header = dict(schema=SCHEMA, run_id=run_id, result_schema=schema)
        self._cap, self._lock = max_record_bytes, RLock()
        self._count, self._last = 0, None
        self._previous, self._roster = None, None
        self._closed = self._failed = False
        with session._lock:
            _require(
                session.current is None
                and not session._advancing
                and not getattr(session, '_failed', False),
                'configure before initial accepted root',
            )
            self._root.mkdir()
            self._directory.mkdir()
            (self._root / 'reactions').mkdir()
            sync_directory(self._root)
            self._tip = publish(self._directory / 'header.json', self._header, self._cap)

    @property
    def accepted_count(self):
        return self._count

    def append(self, point, *, energy=None):
        session = self._session
        with session._lock, self._lock:
            _require(not self._closed and not self._failed, 'recorder closed or failed')
            _require(
                point is not None
                and point is session.current
                and not session._advancing
                and point.parent is self._last
                and point.generation == self._count + 1,
                'current consecutive accepted root required',
            )
            mixed = self._header['result_schema'] == EQUILIBRIUM
            _require(mixed or energy is None, 'spatial energy producer unsupported')
            if mixed:
                run_id = self._header['run_id']
                read_pair = getattr(session, 'equilibrium_and_reactions', None)
                if read_pair is None:
                    body = session.result(point, run_id=run_id)
                    reactions = session.reactions(point, run_id=run_id)
                else:
                    pair = read_pair(point, run_id=run_id)
                    body, reactions = pair['equilibrium'], pair['reactions']
            else:
                body = session.result(point)
            eq = AmbientResultPacket.from_body(body)
            if energy is not None:
                _require(type(energy) is AmbientResultPacket, "detached energy packet required")
                energy = AmbientResultPacket.from_json(
                    energy.to_json(), expected_sha256=energy.sha256
                )
            if mixed:
                side = MixedReactionPacket.from_body(eq, reactions)
            previous, roster = check_sample(
                eq, energy, self._header, self._count, self._previous, self._roster
            )
            row = dict(
                index=self._count,
                previous_sha256=self._tip,
                equilibrium=json.loads(eq.to_json()),
                energy=None if energy is None else json.loads(energy.to_json()),
            )
            try:
                if mixed:
                    self._side_tip = publish(
                        sample_path(self._root / 'reactions', self._count),
                        dict(previous_sha256=self._side_tip, reaction=json.loads(side.to_json())),
                        self._cap,
                    )
                tip = publish(sample_path(self._directory, self._count), row, self._cap)
            except BaseException:
                self._failed = True
                raise
            self._last, self._count, self._tip = point, self._count + 1, tip
            self._previous, self._roster = previous, roster
            return eq

    def finish(self):
        with self._session._lock, self._lock:
            _require(
                not self._closed
                and not self._failed
                and self._count > 0
                and self._session.current is self._last
                and not self._session._advancing,
                'incomplete or failed recorder cannot publish terminal',
            )
            terminal = dict(
                self._header,
                count=self._count,
                tip_sha256=self._tip,
                status='COMPLETE_RECORDED_ACCEPTED_PREFIX',
            )
            try:
                check_archive_layout(self._root, sealed=False)
                verify_prefix(self._directory, terminal, self._cap, completed=False)
                side = check_sidecars(
                    self._root, self._count, self._cap, self._header['result_schema'] == EQUILIBRIUM
                )
                _require(side == self._side_tip, 'reaction chain altered')
                pin = publish(self._directory / 'terminal.json', terminal, self._cap)
                pin = publish(
                    self._root / 'seal.json',
                    dict(schema=ARCHIVE, terminal_sha256=pin, reaction_tip_sha256=side),
                    self._cap,
                )
                sync_directory(self._root.parent)
            except BaseException:
                self._failed = True
                raise
            self._closed = True
            return pin
