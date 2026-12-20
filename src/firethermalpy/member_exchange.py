"""TRI3 producer adapter for the shared fireexchange.member/0.1 contract.

Legacy in-memory tuples retain caller-asserted provenance. Use from_saved_fields
for verified original-byte binding. Shared serialization/interpolation is inherited.
"""
import io
import json
from pathlib import Path

import numpy as np
from fireexchange import (
    SCHEMA, SIGN, UNITS, MemberField as SharedMemberField, MemberFrame,
    array_digest, digest,
)
from .exchange import to_fibers
from .section import ThermalMesh


def mesh_digest(mesh):
    if not isinstance(mesh, ThermalMesh):
        raise TypeError('ThermalMesh required')
    return digest(json.dumps([
        array_digest(np.asarray(mesh.node_loc_xy_m, dtype='<f8')),
        array_digest(np.asarray(mesh.tri_nodes, dtype='<i8')),
        array_digest(np.asarray(mesh.tri_material_id, dtype='<i8')),
    ], separators=(',', ':')).encode())


def _read_bound_source(path, expected_sha256, mesh, times):
    # One byte snapshot: hash and parse the very same original NPZ payload.
    payload = Path(path).read_bytes()
    actual = digest(payload)
    if actual != expected_sha256:
        raise ValueError('original thermal source SHA256 mismatch')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        required = {'nodes_m', 'triangles', 'material_id', 'time_s', 'temperature_C'}
        if not required <= set(z.files) or len(set(z.files)) != len(z.files):
            raise ValueError('invalid thermal source keys')
        for key, expected in [('nodes_m', mesh.node_loc_xy_m), ('triangles', mesh.tri_nodes),
                              ('material_id', mesh.tri_material_id), ('time_s', times)]:
            value = z[key]
            if key in ('triangles', 'material_id') and value.dtype.kind not in 'iu':
                raise ValueError('integer thermal connectivity/material required')
            if not np.array_equal(value, expected):
                raise ValueError('source mesh/time mismatch: ' + key)
        # Optional stored boundary connectivity is checked if present; historical
        # sources did not include it. The member mesh digest remains unchanged.
        if 'boundary_edges' in z.files and not np.array_equal(z['boundary_edges'], mesh.boundary_edge_nodes):
            raise ValueError('source boundary edges mismatch')
        return z['temperature_C'], actual


class MemberField(SharedMemberField):
    """Compatibility subclass; read/write/at/metadata are common implementations."""
    mesh_digest = staticmethod(mesh_digest)

    @classmethod
    def from_fields(cls, *, member_id, section_id, length_m, frame, mode,
                    stations, role_by_material, exclude=()):
        """Legacy tuples: (id,s,mesh,time,T,sha). Caller verifies source bytes.

        This legacy interface cannot prove that a hash belongs to the supplied T.
        Do not use it for a verified producer receipt without external binding.
        """
        stations = list(stations)
        if not stations:
            raise ValueError('no stations')
        fields, hashes = [], []
        md = None
        exclude = tuple(exclude)
        for name, s, mesh, t, T, sha in stations:
            h = cls.mesh_digest(mesh)
            if md is not None and h != md:
                raise ValueError('station meshes differ; remapping not supported')
            md = h
            f = to_fibers(mesh, t, T, role_by_material, exclude=exclude)
            if fields and not np.array_equal(f['time_s'], fields[0]['time_s']):
                raise ValueError('station time grids differ')
            fields.append(f)
            hashes.append(sha)
        f = fields[0]
        arrays = {k: f[k] for k in ('time_s', 'fiber_id', 'source_element_id',
                                    'area_m2', 'material_id', 'material_role')}
        arrays.update(s_m=[s[1] for s in stations],
                      centroid_yz_m=frame.section(f['centroid_xy_m']),
                      temperature_C=np.stack([v['temperature_C'] for v in fields]))
        mesh = stations[0][2]
        excluded = float(mesh.tri_area_m2[~np.isin(np.arange(len(mesh.tri_nodes)), f['source_element_id'])].sum())
        return cls(member_id=member_id, section_id=section_id, length_m=length_m,
                   frame=frame, mode=mode, station_ids=[s[0] for s in stations],
                   source_sha256=hashes, mesh_sha256=md, arrays=arrays,
                   excluded_area_m2=excluded)

    @classmethod
    def from_saved_fields(cls, *, member_id, section_id, length_m, frame, mode,
                          stations, role_by_material, exclude=()):
        """Verified tuples: (id,s,mesh,expected_time,source_path,expected_sha).

        No independently supplied T is accepted: the verified source is the sole
        nodal temperature input. Distinct station SHA rule is enforced by common
        MemberField, exactly as in the original contract.
        """
        bound = []
        for name, s, mesh, times, path, expected in stations:
            T, actual = _read_bound_source(path, expected, mesh, times)
            bound.append((name, s, mesh, times, T, actual))
        return cls.from_fields(member_id=member_id, section_id=section_id,
                               length_m=length_m, frame=frame, mode=mode,
                               stations=bound, role_by_material=role_by_material,
                               exclude=exclude)
