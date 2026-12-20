"""Immutable, SI-based input records for the FS-01 plane frame."""
from dataclasses import dataclass
from numbers import Integral
from math import isfinite


def real(value):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError('expected a finite real number')
    v = float(value)
    if not isfinite(v):
        raise ValueError('expected a finite real number')
    return v


def index(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError('indices must be nonnegative integers')
    return int(value)


@dataclass(frozen=True)
class Node:
    x: float
    y: float
    def __post_init__(self):
        for name in ('x', 'y'):
            object.__setattr__(self, name, real(getattr(self, name)))


@dataclass(frozen=True)
class ElasticSection:
    E: float
    A: float
    I: float
    def __post_init__(self):
        for name in ('E', 'A', 'I'):
            v = real(getattr(self, name))
            if v <= 0:
                raise ValueError(f'{name} must be positive')
            object.__setattr__(self, name, v)


@dataclass(frozen=True)
class FrameMember:
    start: int
    end: int
    section: ElasticSection
    def __post_init__(self):
        for name in ('start', 'end'):
            object.__setattr__(self, name, index(getattr(self, name)))
        if self.start == self.end or not isinstance(self.section, ElasticSection):
            raise ValueError('member requires distinct nodes and elastic section')


@dataclass(frozen=True)
class Restraint:
    node: int
    dof: int
    def __post_init__(self):
        object.__setattr__(self, 'node', index(self.node))
        object.__setattr__(self, 'dof', index(self.dof))
        if self.dof >= 3:
            raise ValueError('DOF must be 0, 1 or 2')


@dataclass(frozen=True)
class NodalLoad:
    node: int
    fx: float = 0.
    fy: float = 0.
    mz: float = 0.
    def __post_init__(self):
        object.__setattr__(self, 'node', index(self.node))
        for name in ('fx', 'fy', 'mz'):
            object.__setattr__(self, name, real(getattr(self, name)))


@dataclass(frozen=True)
class Model:
    nodes: tuple[Node, ...]
    members: tuple[FrameMember, ...]
    restraints: tuple[Restraint, ...] = ()
    loads: tuple[NodalLoad, ...] = ()
    def __post_init__(self):
        for name, cls in [('nodes',Node),('members',FrameMember),('restraints',Restraint),('loads',NodalLoad)]:
            seq = tuple(getattr(self, name))
            if not all(isinstance(v, cls) for v in seq):
                raise ValueError(f'invalid {name} record')
            object.__setattr__(self, name, seq)
        if not self.nodes or not self.members:
            raise ValueError('empty model')
        n = len(self.nodes)
        if any(max(m.start,m.end)>=n for m in self.members) or any(r.node>=n for r in (*self.restraints,*self.loads)):
            raise ValueError('node index out of range')
        if len(set(self.restraints)) != len(self.restraints):
            raise ValueError('duplicate restraint')


def node_dofs(i):
    return (3*i, 3*i+1, 3*i+2)
