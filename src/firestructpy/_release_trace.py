"""Passive trace of local release evaluations (observation only).

No solver, certification or publication API. Context-local and passive on a valid source path.
Observer faults invalidate the trace, not the original numerical exceptions.
Origin: FD81 research observation EV01 (renamed to a functional name in D1-3 cleanup).

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256

import numpy as np

_sink = ContextVar('release_trace_sink', default=None)


def active():
    return _sink.get() is not None


def raw(a):
    a = np.asarray(a)
    if a.dtype.kind not in 'fiu':
        raise ValueError('unsupported array dtype')
    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<'), copy=False))
    return dict(dtype=a.dtype.str, shape=list(a.shape), hex=a.tobytes().hex())


def encode(v):
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, (float, np.floating)):
        return float(v).hex()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return raw(v)
    if isinstance(v, (list, tuple)):
        return [encode(x) for x in v]
    if isinstance(v, dict):
        return {k: encode(x) for k, x in v.items()}
    if hasattr(v, 'rotation_rows') and hasattr(v, 'displacement_m'):
        return dict(
            reference=encode(v.reference_position_m),
            rotation=encode(v.rotation_rows),
            displacement=encode(v.displacement_m),
        )
    raise TypeError(type(v).__name__)


def digest(v):
    return sha256(
        json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def error_chain(exc):
    out = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        row = dict(type=type(exc).__name__, message=str(exc))
        for k in ('reason', 'detail', 'code', 'field', 'point_ids'):
            if hasattr(exc, k):
                row[k] = encode(getattr(exc, k))
        out.append(row)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return out


def payload_record(p):
    if p is None:
        return None
    # Explicit actual FiberElementResponse readback, not pickle/id as cross-run identity.
    out = dict(
        force=raw(p.internal_force_N_Nm),
        spatial=raw(p.spatial_tangent),
        chart=raw(p.chart_hessian),
        poses=encode(p.poses),
        stations=[],
    )
    for i, (section, old, new) in enumerate(
        zip(p.section_results, p.base_state.stations, p.trial_state.stations, strict=True)
    ):
        if section.base_state is not old or section.trial_state is not new:
            raise ValueError('station lineage')
        row = dict(
            station=i, strain=raw(section.strain_total), stress=raw(section.stress_Pa), blocks=[]
        )
        for j, (m, b, t) in enumerate(
            zip(section.material_response, old.blocks, new.blocks, strict=True)
        ):
            if m.base_state is not b or m.trial_state is not t:
                raise ValueError('material lineage')
            row['blocks'].append(
                dict(
                    material=j,
                    point_ids=raw(m.material_point_id),
                    branch=raw(m.branch),
                    stress=raw(m.stress_Pa),
                    tangent=raw(m.tangent_Pa),
                    substeps=raw(m.substeps),
                    history={f.name: raw(t.field(f.name)) for f in t.schema.fields},
                )
            )
        out['stations'].append(row)
    return out


class Ledger:
    def __init__(self, parent_reader):
        self.read = parent_reader
        self.parent = parent_reader()
        self.rows = []
        self.faults = []
        self.local_id = -1
        self.assembly = -1
        self.current_eval = None
        self.accepted_trial = None

    def record(self, event, **fields):
        if event == 'ASSEMBLY_BEGIN':
            self.assembly += 1
        if event == 'LOCAL_BEGIN':
            self.local_id += 1
            self.current_eval = None
            self.accepted_trial = None
        p = self.read()
        if p != self.parent:
            self.faults.append('PARENT_CHANGED')
        seq = len(self.rows)
        row = dict(
            seq=seq,
            event=event,
            assembly=self.assembly,
            local_id=self.local_id,
            parent=p,
            **encode(fields),
        )
        if event == 'CURRENT_EVAL_BEGIN':
            row['from_accepted_trial'] = self.accepted_trial
            self.current_eval = seq
            self.accepted_trial = None
        if event.startswith('TRIAL_'):
            row['current_eval'] = self.current_eval
        if event == 'TRIAL_ACCEPT':
            self.accepted_trial = seq
        row['previous_sha256'] = self.rows[-1]['sha256'] if self.rows else None
        row['sha256'] = digest(row)
        self.rows.append(row)

    def receipt(self):
        return dict(
            scope='ENGINEERING_DIAGNOSTIC_ONLY',
            parent=self.parent,
            rows=self.rows,
            faults=self.faults,
            physical_certificate=False,
        )


@contextmanager
def observe(ledger):
    if active():
        raise RuntimeError('nested diagnostic prohibited')
    token = _sink.set(ledger)
    try:
        yield
    finally:
        _sink.reset(token)


def emit(event, **fields):
    s = _sink.get()
    if s is not None:
        try:
            s.record(event, **fields)
        except Exception as exc:
            s.faults.append(f'{event}: {type(exc).__name__}: {exc}')


def emit_error(event, exc, **fields):
    if active():
        try:
            emit(event, chain=error_chain(exc), **fields)
        except Exception as e:
            _sink.get().faults.append(f'{event}: {type(e).__name__}: {e}')


@contextmanager
def local_scope(b):
    if not active():
        yield
        return
    emit('LOCAL_BEGIN', b=b)
    try:
        yield
    except BaseException as exc:
        emit_error('LOCAL_FAILURE', exc)
        raise
    else:
        emit('LOCAL_END')


def observed_evaluation(snapshot, evaluate, b, nb, index, cut, *, event_prefix=None):
    if not active():
        return snapshot(evaluate(b), nb)
    prefix = event_prefix or ('CURRENT' if cut is None else 'TRIAL')
    emit(prefix + '_EVAL_BEGIN', iteration=index, cut=cut, b=b)
    try:
        result = snapshot(evaluate(b), nb)
    except BaseException as exc:
        emit_error(prefix + '_EVAL_FAILURE', exc, iteration=index, cut=cut, b=b)
        raise
    r, k, p = result
    try:
        # A readback error must not change the original numerical outcome.
        emit(
            prefix + '_EVAL_END',
            iteration=index,
            cut=cut,
            b=b,
            residual=r,
            tangent=k,
            payload=payload_record(p),
        )
    except Exception as exc:
        _sink.get().faults.append(f'PAYLOAD: {type(exc).__name__}: {exc}')
    return result
