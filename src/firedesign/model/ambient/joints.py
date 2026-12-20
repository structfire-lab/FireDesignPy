"""Linear joint ports between separately meshed modules, in fixed global axes.

Each slave is attached to one master. A rigid offset belongs to the master.
Keep all six components rigid unless explicitly released or assigned a spring.
"""

from dataclasses import dataclass

from structdesignpy import joints as _mechanics
from structdesignpy.core import Dof
from structdesignpy.solvers.linear_static import LinearStaticModel, LinearStaticResult

from .mesh import Reaction


@dataclass(frozen=True, slots=True)
class JointPort:
    """Per-axis stiffness in N/m or N m/rad. An explicit zero releases that component."""

    master: str
    slave: str
    stiffness: tuple[tuple[Dof, float], ...] = ()
    offset_m: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        checked = _to_sdpy(self)
        object.__setattr__(self, "offset_m", checked.offset_m)
        object.__setattr__(self, "stiffness", checked.stiffness)


def _to_sdpy(port):
    return _mechanics.JointPort(port.master, port.slave, port.stiffness, port.offset_m)


@dataclass(frozen=True, slots=True)
class PortResponse:
    master: str
    slave: str
    relative_translation_m: tuple
    relative_rotation_rad: tuple
    slave_force_N: tuple
    slave_moment_Nm: tuple


@dataclass(frozen=True, slots=True)
class JointFrameResult:
    """Use reactions for physical supports. The raw solve includes auxiliary restraints."""

    model: LinearStaticModel
    raw: LinearStaticResult
    reactions: tuple[Reaction, ...]
    ports: tuple[PortResponse, ...]


def solve_joint_frame(nodes_m, members, supports, ports, nodal_loads=()):
    """Use SDPy mechanics and retain the project types and physical support order."""
    ports = tuple(ports)
    if any(type(p) is not JointPort for p in ports):
        raise TypeError("JointPort required")
    result = _mechanics.solve_joint_frame(
        nodes_m, members, supports, tuple(map(_to_sdpy, ports)), nodal_loads
    )
    # The physical reactions already include slave transfer. Auxiliary rows stay in raw.
    reactions = tuple(Reaction(x.node, x.dof, x.value, x.unit) for x in result.reactions)
    responses = tuple(
        PortResponse(
            p.master,
            p.slave,
            p.relative_translation_m,
            p.relative_rotation_rad,
            p.slave_force_N,
            p.slave_moment_Nm,
        )
        for p in result.ports
    )
    return JointFrameResult(result.model, result.raw, reactions, responses)
