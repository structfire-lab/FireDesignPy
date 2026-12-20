"""Scoped A09-C linearized assembly: one root-fixed 4 m cantilever fixture.
Not a general structural solver; all coordinates here are reference-linearized.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from firestructpy.elements.connections.linear_spring3d import LinearSpring3D

from ...elements.frame3d_reference import (
    ElasticSection3D,
    NodePose3D,
    ReferenceFrame3D,
    global_reference_tangent,
)
from ...elements.rigid_link3d import FiniteRigidLink3D
from ..releases.local_release import LocalEvaluation, equilibrate_local
from ..spatial.rigid_link_reduction3d import RigidLinkBinding3D, RigidLinkReduction3D


@dataclass(frozen=True, slots=True)
class LinearCombinedResult:
    retained: tuple
    expanded: tuple
    b_rad: float
    root_reaction: tuple
    master_reaction: tuple
    ground_reaction_N: float
    free_residual_N: float
    released_moment_Nm: float
    energy_J: float
    external_balance_N_Nm: tuple
    local_iterations: tuple


def linear_combined_cantilever():
    """Registered A09-C; no global path, no nonlinear combination claim."""
    length = 4.0
    force = 1000.0
    work = force * length
    section = ElasticSection3D(
        210e9, 80e9, 1 / 256, (1 / 256) * 0.0625**2, (1 / 256) * 0.125**2, 1 / 65536
    )
    nodes = ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.25, 0.0, 0.0))
    k_beam = global_reference_tangent(
        ReferenceFrame3D.from_endpoints(*nodes[:2], (0.0, 0.0, 1.0)), section
    )
    # External tip rotation stays a retained DOF; physical beam rotation gets b.
    transform = np.zeros((12, 13))
    transform[:, :12] = np.eye(12)
    transform[11, 12] = 1.0
    k13 = transform.T @ k_beam @ transform
    dq = np.array([length] * 3 + [1.0] * 3 + [length] * 3 + [1.0] * 4)
    khat = k13 * np.outer(dq, dq) / work

    def beam_condense(retained):
        u = np.asarray(retained) / dq[:-1]

        def evaluate(b):
            return LocalEvaluation(khat @ np.r_[u, b], khat)

        return equilibrate_local(evaluate, (0.0,))

    # Pure reference linearization of the link. Do not include current G term.
    identity = tuple(map(tuple, np.eye(3)))
    link = FiniteRigidLink3D((0.25, 0.0, 0.0), identity)
    fixed = tuple(range(6)) + (6, 8, 9, 10, 11)
    reduction = RigidLinkReduction3D(nodes, (RigidLinkBinding3D(1, 2, link),), fixed)
    poses = tuple(NodePose3D.initial(x) for x in nodes[:2])
    _, jac, _ = reduction.expand(poses)
    condensed = beam_condense(np.zeros(12))
    full = np.zeros((18, 18))
    full[:12, :12] = np.asarray(condensed.tangent) * work / np.outer(dq[:-1], dq[:-1])
    spring = LinearSpring3D((0.0, 1.0, 0.0), 2e6, 'translation')
    full[12:18, 12:18] = np.asarray(spring.evaluate(0.0, 0.0).tangent)[6:, 6:]
    load = np.zeros(18)
    load[13] = force
    reduced = jac.T @ full @ jac
    free = np.array(reduction.free_reduced_dofs)
    u = np.zeros(12)
    u[free] = np.linalg.solve(reduced[np.ix_(free, free)], (jac.T @ load)[free])
    ufull = jac @ u
    result = beam_condense(u)
    b = float(result.b[0])
    ubeam = transform @ np.r_[u, b]
    beam_force = k_beam @ ubeam
    ks = spring.evaluate(0.0, ufull[13])
    full_r = np.zeros(18)
    full_r[:12] = beam_force
    full_r[12:18] = ks.residual[6:]
    full_r -= load
    # Reactions in the reduced fixed DOFs are the signed constraint forces.
    reduced_r = jac.T @ full_r
    root = reduced_r[:6].copy()
    master = reduced_r[6:12].copy()
    ground = -ks.force_or_moment
    free_residual = float(master[1])
    master[1] = 0.0
    if abs(free_residual) / force > 1e-9:
        raise ValueError("combined fixture free equilibrium")
    external_force = root[:3] + master[:3] + np.array((0.0, force + ground, 0.0))
    external_moment = (
        root[3:]
        + master[3:]
        + np.cross(nodes[1], master[:3])
        + np.cross(nodes[2], (0.0, force + ground, 0.0))
    )
    energy = 0.5 * float(ubeam @ k_beam @ ubeam) + ks.energy_J
    return LinearCombinedResult(
        tuple(u),
        tuple(ufull),
        b,
        tuple(root),
        tuple(master),
        ground,
        free_residual,
        float(beam_force[11]),
        energy,
        tuple(np.r_[external_force, external_moment]),
        result.iterations,
    )
