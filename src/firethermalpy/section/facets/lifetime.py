"""Process-local data seal for the private fixed-topology facet review.

This is not a persistent cache identity or an admission of production material data.
It checks the admitted data graph, not arbitrary Python methods or concurrent writers.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from fractions import Fraction
from hashlib import sha256
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix

from ...thermal_properties_float64 import Float64ThermalPropertyKernel
from ..material_table import MaterialTable
from ..mesh import ThermalMesh


def _data_seal(value):
    """Record exact array contents, structure and local identities, without pickle."""
    kind = type(value)
    if value is None or kind in (bool, int, str, Fraction):
        return kind, value
    if kind is float:
        return kind, value.hex()
    if kind is bytes:
        return kind, sha256(value).digest()
    if isinstance(value, np.generic):
        if value.dtype.kind not in "bifu":
            raise ValueError("HT_FACET_LIFETIME_UNSUPPORTED_DATA")
        return kind, value.dtype.str, value.tobytes()
    if kind is np.ndarray:
        if value.dtype.kind not in "bifu":
            raise ValueError("HT_FACET_LIFETIME_UNSUPPORTED_DATA")
        return (kind, id(value), value.dtype.str, value.shape, value.strides,
                value.flags.writeable, sha256(value.tobytes()).digest())
    if kind is csr_matrix:
        return (kind, id(value), value.shape, _data_seal(value.data),
                _data_seal(value.indices), _data_seal(value.indptr))
    if kind in (tuple, list):
        return kind, tuple(_data_seal(item) for item in value)
    if kind in (dict, MappingProxyType):
        return kind, tuple((_data_seal(key), _data_seal(item)) for key, item in value.items())
    if kind in (ThermalMesh, MaterialTable):
        return kind, id(value), _data_seal(vars(value))
    if kind is Float64ThermalPropertyKernel:
        return (kind, id(value), tuple((name, _data_seal(getattr(value, name)))
                                       for name in kind.__slots__))
    if is_dataclass(value) and kind.__module__.startswith("firethermalpy."):
        return (kind, id(value), tuple((field.name, _data_seal(getattr(value, field.name)))
                                       for field in fields(value)))
    raise ValueError("HT_FACET_LIFETIME_UNSUPPORTED_DATA")
