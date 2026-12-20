"""Review-only FireExchange -> constant-section 2D thermoelastic input.

No default solver, no temperature conversion in this adapter. A caller must
explicitly supply the solver callback after all input checks have passed.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from hashlib import sha1, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from numbers import Real, Integral
import re
import numpy as np
import fireexchange
from fireexchange import MemberField, MemberFrame
from .model import Node, Restraint, NodalLoad
from .sections import Fiber, FiberSection
from .thermoelastic import ThermalMember, ThermalModel

ENGINE_PIN = '4af95c971daa69215e7185e3e4e274f46dc700c7'
READER_PIN = 'a332142cb4063fc182152a0c79ebc4cfa330b287'
ENGINE_BLOBS = {
    '__init__.py': 'e64684f3044bf798192bafc96961b72ddd6af804',
    'model/__init__.py': 'ffeaa845cee231a6a0a3f9c90a788fee5e02e11d',
    'sections/__init__.py': 'bf92d72f928d5641df779d0046929010e139a037',
    'thermoelastic/__init__.py': 'bed1234b6e7da7f6b8e339864a796eb137fb356d',
    'solve/__init__.py': '847d5562e140a7d3ecc8053dd9cebf10134b8772',
    'solve/static.py': '67260c182c4ebc965d3ffae19d6b26cdde03e33e',
    'solve/assembly.py': 'b6020c553f020ba039beba39c121fbb0a3c32afc',
    'elements/__init__.py': 'd212b7c8f9f7ab3af0e6daea2096278b7ce6ce6f',
    'elements/frame2d.py': '5d7d93ee7148dc8ebe41b6f3cb1d5ba63c2d77de',
}
READER_BLOBS = {'__init__.py': '2b71b1acfd5f79890feb067d0c646b9073e33ec3',
                'member.py': 'b166e0c96a0e3ff089f2ba11e882a598113a3e77'}


def _blob(data):
    return sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()


def verify_pins():
    for root, pins in ((Path(__file__).parent, ENGINE_BLOBS),
                       (Path(fireexchange.__file__).parent, READER_BLOBS)):
        for rel, expected in pins.items():
            if _blob((root / rel).read_bytes()) != expected:
                raise ValueError('source pin mismatch: ' + rel)


def _number(x):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not np.isfinite(x):
        raise ValueError('finite real required')
    return float(x)


def _id(x):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x < 0:
        raise ValueError('nonnegative integer ID required')
    return int(x)


def _name(x):
    if not isinstance(x, str) or not x.strip():
        raise ValueError('nonempty identifier required')
    return x


def _sha(x):
    if not isinstance(x, str) or re.fullmatch('[0-9a-f]{64}', x) is None:
        raise ValueError('expected SHA256 required')
    return x


def _equal(a, b, atol):
    return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=atol)


@dataclass(frozen=True)
class FiberBinding:
    fiber_id: int
    source_element_id: int
    material_id: int
    material_role: str
    y_m: float
    z_m: float
    area_m2: float
    E_Pa: float
    alpha_per_C: float
    reference_C: float

    def __post_init__(self):
        for key in ('fiber_id', 'source_element_id', 'material_id'):
            object.__setattr__(self, key, _id(getattr(self, key)))
        _name(self.material_role)
        for key in ('y_m', 'z_m', 'area_m2', 'E_Pa', 'alpha_per_C', 'reference_C'):
            object.__setattr__(self, key, _number(getattr(self, key)))
        if self.area_m2 <= 0 or self.E_Pa <= 0 or self.reference_C < -273.15:
            raise ValueError('invalid structural fiber properties')


@dataclass(frozen=True)
class ExpectedMember:
    member_id: str
    section_id: str
    length_m: float
    frame: MemberFrame
    fibers: tuple[FiberBinding, ...]
    manifest_sha256: str
    npz_sha256: str

    def __post_init__(self):
        _name(self.member_id); _name(self.section_id)
        object.__setattr__(self, 'length_m', _number(self.length_m))
        _sha(self.manifest_sha256); _sha(self.npz_sha256)
        if self.length_m <= 0 or not isinstance(self.frame, MemberFrame):
            raise ValueError('invalid expected length/frame')
        rows = tuple(self.fibers)
        if not rows or any(type(r) is not FiberBinding for r in rows):
            raise ValueError('explicit structural fiber bindings required')
        if len({r.fiber_id for r in rows}) != len(rows) or len({r.source_element_id for r in rows}) != len(rows):
            raise ValueError('duplicate expected fiber/source ID')
        object.__setattr__(self, 'fibers', rows)


def _read_pinned(directory, expected):
    # Parse exactly the bytes whose digests enter the receipt (no second read of source).
    path = Path(directory)
    files = {n: (path / n).read_bytes() for n in ('manifest.json', 'arrays.npz')}
    hashes = {n: sha256(b).hexdigest() for n, b in files.items()}
    if hashes != {'manifest.json': expected.manifest_sha256, 'arrays.npz': expected.npz_sha256}:
        raise ValueError('input SHA256 mismatch')
    with TemporaryDirectory() as tmp:
        for name, data in files.items():
            (Path(tmp) / name).write_bytes(data)
        field = MemberField.read(tmp)
    return field, hashes


def _validate_field(field, spec):
    if (field.member_id, field.section_id) != (spec.member_id, spec.section_id):
        raise ValueError('member/section ID mismatch')
    if not _equal(field.length_m, spec.length_m, 1e-12):
        raise ValueError('member length mismatch')
    for name in ('origin_m', 'basis', 'xy_to_yz', 'offset_yz_m'):
        if not _equal(getattr(field.frame, name), getattr(spec.frame, name), 1e-12):
            raise ValueError('member frame mismatch: ' + name)
    # Current 2D engine is global XY with local z=+global Z; reject out-of-plane use.
    if not _equal(field.frame.basis[2], [0, 0, 1], 1e-12) or abs(field.frame.origin_m[2]) > 1e-12:
        raise ValueError('outside supported XY frame')
    if field.excluded_area_m2 != 0:
        raise ValueError('excluded area needs separate structural qualification')
    a = field.arrays
    lookup = {int(fid): i for i, fid in enumerate(a['fiber_id'])}
    if set(lookup) != {r.fiber_id for r in spec.fibers}:
        raise ValueError('fiber ID set mismatch')
    indices = []
    for r in spec.fibers:
        i = lookup[r.fiber_id]; indices.append(i)
        if (int(a['source_element_id'][i]), int(a['material_id'][i]), str(a['material_role'][i])) != (r.source_element_id, r.material_id, r.material_role):
            raise ValueError('fiber source/material mismatch')
        if not _equal(a['centroid_yz_m'][i], [r.y_m, r.z_m], 1e-12):
            raise ValueError('fiber local coordinate mismatch')
        if not _equal(a['area_m2'][i], r.area_m2, 1e-15):
            raise ValueError('fiber area mismatch')
    return indices


def _sample(field, spec, indices, s_m, time_s):
    s_m, time_s = _number(s_m), _number(time_s)
    temperatures = field.at(s_m, time_s)
    # The serialized centroid is already in local yz. Never apply xy_to_yz again.
    rows = []
    for r, i in zip(spec.fibers, indices):
        temperature = float(temperatures[i])
        if not np.isfinite(temperature) or temperature < -273.15:
            raise ValueError('invalid absolute temperature')
        rows.append(dict(asdict(r), source_array_index=i, structural_fiber_id=str(r.fiber_id), temperature_C=temperature))
    return rows


def _receipt(field, hashes, rows, s_m, time_s):
    return {
        'status': 'INPUT_VALIDATED_NOT_SOLVER_QUALIFICATION',
        'engine_commit': ENGINE_PIN, 'reader_commit': READER_PIN,
        'engine_git_blobs': ENGINE_BLOBS.copy(), 'reader_git_blobs': READER_BLOBS.copy(),
        'adapter_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'manifest_sha256': hashes['manifest.json'], 'npz_sha256': hashes['arrays.npz'],
        'member_id': field.member_id, 'section_id': field.section_id, 'length_m': field.length_m,
        'frame': field.frame.metadata(), 'mode': field.mode, 'station_ids': list(field.station_ids),
        'source_sha256': list(field.source_sha256), 'source_bytes_verified': False,
        'mesh_sha256': field.mesh_sha256, 'station_s_m': field.arrays['s_m'].tolist(),
        'time_grid_s': field.arrays['time_s'].tolist(), 'evaluation_s_m': float(s_m),
        'evaluation_time_s': float(time_s), 'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'thermal_strain_owner': 'firestructpy.sections.FiberSection: alpha*(T-Tref)',
        'fiber_assignment': rows,
    }


def read_sample(directory, expected, *, s_m, time_s):
    """Validate and sample uniform or stations field. No model/solver dispatch."""
    verify_pins()
    field, hashes = _read_pinned(directory, expected)
    indices = _validate_field(field, expected)
    rows = _sample(field, expected, indices, s_m, time_s)
    return _receipt(field, hashes, rows, s_m, time_s)


def prepare_model(directory, expected, *, nodes, restraints, loads=(), time_s):
    """One straight, constant-section 2D element; fail closed on stations mode."""
    verify_pins()
    field, hashes = _read_pinned(directory, expected)
    indices = _validate_field(field, expected)
    if field.mode != 'uniform':
        raise ValueError('stations field: no longitudinal projection qualified')
    nodes, restraints, loads = tuple(nodes), tuple(restraints), tuple(loads)
    if len(nodes) != 2 or any(type(n) is not Node for n in nodes):
        raise ValueError('exactly two structural nodes required')
    origin = field.frame.origin_m[:2]
    endpoint = origin + field.length_m * field.frame.basis[0, :2]
    if not _equal([[n.x, n.y] for n in nodes], [origin, endpoint], 1e-12):
        raise ValueError('structural endpoints/orientation/length mismatch')
    if any(type(r) is not Restraint or r.node > 1 for r in restraints) or len(set(restraints)) != len(restraints):
        raise ValueError('invalid restraints')
    if any(type(p) is not NodalLoad or p.node > 1 for p in loads):
        raise ValueError('invalid loads')
    # Rigid motions in XY: translations and rotation about the start. Only a
    # kinematic rank test, not a stiffness assembly or solve.
    dx, dy = endpoint - origin
    rb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                   [1, 0, -dy], [0, 1, dx], [0, 0, 1]], dtype=float)
    fixed = [3*r.node+r.dof for r in restraints]
    if len(fixed) < 3 or np.linalg.matrix_rank(rb[fixed]) != 3:
        raise ValueError('unrestrained rigid body mode')
    s = field.length_m / 2
    rows = _sample(field, expected, indices, s, time_s)
    section = FiberSection(tuple(Fiber(r['structural_fiber_id'], r['y_m'], r['area_m2'],
                                      r['E_Pa'], r['alpha_per_C'], r['temperature_C'], r['reference_C']) for r in rows))
    model = ThermalModel(nodes, (ThermalMember(0, 1, section),), restraints, loads)
    receipt = _receipt(field, hashes, rows, s, time_s)
    receipt.update(nodes_m=[[n.x, n.y] for n in nodes], fixed_dofs=sorted(fixed),
                   nodal_loads=[asdict(p) for p in loads], spatial_policy='uniform_whole_element')
    return model, receipt


def consume(directory, expected, *, solver, **kwargs):
    """Explicit callback; all input validation precedes exactly one dispatch.

    The review tests inject only mocks; no default real solver is imported here.
    """
    if not callable(solver):
        raise ValueError('explicit solver callback required')
    model, receipt = prepare_model(directory, expected, **kwargs)
    return solver(model), receipt
