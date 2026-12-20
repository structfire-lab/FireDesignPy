"""A09-L single-level rigid-link elimination, without changing D1-2 API.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, issparse

from ...elements.frame3d_reference import NodePose3D
from ...elements.rigid_link3d import FiniteRigidLink3D


@dataclass(frozen=True, slots=True)
class RigidLinkBinding3D:
    master: int
    slave: int
    link: FiniteRigidLink3D


@dataclass(frozen=True, slots=True, eq=False)
class RigidLinkReduction3D:
    references: tuple
    bindings: tuple
    fixed_dofs: tuple = ()

    def __post_init__(self):
        refs = tuple(NodePose3D.initial(x).reference_position_m for x in self.references)
        links = tuple(self.bindings)
        fixed = tuple(self.fixed_dofs)
        n = len(refs)
        if not n or any(type(x) is not int or not 0 <= x < 6 * n for x in fixed):
            raise ValueError('invalid fixed DOFs')
        if len(set(fixed)) != len(fixed):
            raise ValueError('duplicate fixed DOF')
        slaves, masters = set(), set()
        for item in links:
            if (
                type(item) is not RigidLinkBinding3D
                or type(item.link) is not FiniteRigidLink3D
                or any(type(i) is not int or not 0 <= i < n for i in (item.master, item.slave))
            ):
                raise ValueError('invalid rigid link binding')
            if item.master == item.slave or item.slave in slaves:
                raise ValueError('self link or duplicate slave')
            slaves.add(item.slave)
            masters.add(item.master)
            # Exact registration, no tolerance-based coordinate repair.
            expected = tuple(np.asarray(refs[item.master]) + item.link.reference_offset_m)
            if refs[item.slave] != expected:
                raise ValueError('slave reference does not match registered offset')
        if slaves & masters:
            raise ValueError('cycles and chained links unsupported')
        if any(d // 6 in slaves for d in fixed):
            raise ValueError('slave support conflicts with elimination')
        fixed_set = set(fixed)
        for i in range(n):
            rot = set(range(6 * i + 3, 6 * i + 6)) & fixed_set
            if len(rot) not in (0, 3):
                raise ValueError('partial spatial rotational restraint unsupported')
        object.__setattr__(self, 'references', refs)
        object.__setattr__(self, 'bindings', links)
        object.__setattr__(self, 'fixed_dofs', tuple(sorted(fixed)))

    @property
    def retained_nodes(self):
        slaves = {item.slave for item in self.bindings}
        return tuple(i for i in range(len(self.references)) if i not in slaves)

    @property
    def retained_dofs(self):
        return tuple(6 * i + j for i in self.retained_nodes for j in range(6))

    @property
    def free_reduced_dofs(self):
        fixed = set(self.fixed_dofs)
        return tuple(i for i, d in enumerate(self.retained_dofs) if d not in fixed)

    def expand(self, retained_poses):
        """Pure mapping, retains caller's immutable masters; no state publication."""
        retained = tuple(retained_poses)
        if len(retained) != len(self.retained_nodes):
            raise ValueError('complete retained poses required')
        poses = [None] * len(self.references)
        cols = {node: j for j, node in enumerate(self.retained_nodes)}
        jac = np.zeros((6 * len(poses), 6 * len(retained)))
        kinematics = []
        for node, pose in zip(self.retained_nodes, retained, strict=True):
            if type(pose) is not NodePose3D or pose.reference_position_m != self.references[node]:
                raise ValueError('retained pose reference mismatch')
            poses[node] = pose
            j = cols[node]
            jac[6 * node : 6 * node + 6, 6 * j : 6 * j + 6] = np.eye(6)
        for item in self.bindings:
            kin = item.link.kinematics(poses[item.master])
            if kin.slave_pose.reference_position_m != self.references[item.slave]:
                raise ValueError('slave pose reference mismatch')
            poses[item.slave] = kin.slave_pose
            j = cols[item.master]
            jac[6 * item.slave : 6 * item.slave + 6, 6 * j : 6 * j + 6] = kin.jacobian
            kinematics.append(kin)
        return tuple(poses), jac, tuple(kinematics)

    def reduce(self, retained_poses, residual, spatial_tangent):
        """Full residual includes all internal/external actions exactly once."""
        poses, jac, kinematics = self.expand(retained_poses)
        r = np.array(residual, dtype=float, copy=True)
        k = np.array(spatial_tangent, dtype=float, copy=True)
        n = len(poses) * 6
        if r.shape != (n,) or k.shape != (n, n) or not all(np.isfinite(x).all() for x in (r, k)):
            raise ValueError('invalid full residual/tangent')
        reduced = jac.T @ r
        tangent = jac.T @ k @ jac
        for item, kin in zip(self.bindings, kinematics, strict=True):
            # d(p x F)/dtheta = S(F)S(p); use basis-direction cross products.
            p = np.asarray(kin.current_offset_m)
            force = r[6 * item.slave : 6 * item.slave + 3]
            block = np.column_stack([np.cross(np.cross(e, p), force) for e in np.eye(3)])
            j = self.retained_nodes.index(item.master) * 6 + 3
            tangent[j : j + 3, j : j + 3] += block
        if not np.isfinite(reduced).all() or not np.isfinite(tangent).all():
            raise ValueError('nonfinite reduced response')
        return reduced, tangent

    def _expand_kinematics(self, retained_poses):
        """Expand poses and link kinematics in linear storage, without a Jacobian."""
        retained = tuple(retained_poses)
        nodes = self.retained_nodes
        if len(retained) != len(nodes):
            raise ValueError("complete retained poses required")
        poses = [None] * len(self.references)
        for node, pose in zip(nodes, retained, strict=True):
            if type(pose) is not NodePose3D or pose.reference_position_m != self.references[node]:
                raise ValueError("retained pose reference mismatch")
            poses[node] = pose
        kinematics = []
        for item in self.bindings:
            kin = item.link.kinematics(poses[item.master])
            if kin.slave_pose.reference_position_m != self.references[item.slave]:
                raise ValueError("slave pose reference mismatch")
            poses[item.slave] = kin.slave_pose
            kinematics.append(kin)
        return tuple(poses), tuple(kinematics)

    def expand_poses(self, retained_poses: tuple[NodePose3D, ...]) -> tuple[NodePose3D, ...]:
        """Return the complete pose tuple without allocating a constraint matrix."""
        return self._expand_kinematics(retained_poses)[0]

    def expand_sparse(
        self,
        retained_poses: tuple[NodePose3D, ...],
    ) -> tuple[tuple[NodePose3D, ...], csr_matrix, tuple]:
        """Return poses, CSR J (n_dof_full, n_dof_retained), and link kinematics.

        Each retained DOF contributes one unit entry. Each slave contributes at
        most twelve nonzero entries for its identity and offset cross blocks.
        No full dense matrix is allocated; the dense API is kept as a reference.
        """
        poses, kinematics = self._expand_kinematics(retained_poses)
        nodes = self.retained_nodes
        cols = {node: i for i, node in enumerate(nodes)}
        n_dof_retained = 6 * len(nodes)
        row_parts = [np.asarray(self.retained_dofs, dtype=np.int64)]
        col_parts = [np.arange(n_dof_retained, dtype=np.int64)]
        data_parts = [np.ones(n_dof_retained)]
        for item, kin in zip(self.bindings, kinematics, strict=True):
            block = kin.jacobian
            row, col = np.nonzero(block)
            row_parts.append(6 * item.slave + row)
            col_parts.append(6 * cols[item.master] + col)
            data_parts.append(block[row, col])
        jac = coo_matrix(
            (np.concatenate(data_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
            shape=(6 * len(poses), n_dof_retained),
        ).tocsr()
        if not np.isfinite(jac.data).all():
            raise ValueError("nonfinite constraint Jacobian")
        return poses, jac, kinematics

    def pullback_residual(
        self, retained_poses: tuple[NodePose3D, ...], residual: np.ndarray
    ) -> np.ndarray:
        """Reduce a full spatial residual without forming or multiplying a tangent."""
        poses, jac, _ = self.expand_sparse(retained_poses)
        if np.iscomplexobj(residual):
            raise ValueError("complex full residual unsupported")
        r = np.asarray(residual, dtype=float)
        if r.shape != (6 * len(poses),) or not np.isfinite(r).all():
            raise ValueError("invalid full residual")
        reduced = jac.T @ r
        if not np.isfinite(reduced).all():
            raise ValueError("nonfinite reduced residual")
        return reduced

    def reduce_sparse(
        self,
        retained_poses: tuple[NodePose3D, ...],
        residual: np.ndarray,
        spatial_tangent: csr_matrix,
    ) -> tuple[np.ndarray, csr_matrix]:
        """Reduce full residual and CSR spatial tangent, retaining the geometric term.

        K_reduced = J.T @ K @ J + G(residual), with no symmetry assumption.
        Residual includes dead external forces. Inputs are not modified.
        """
        poses, jac, kinematics = self.expand_sparse(retained_poses)
        n_dof = 6 * len(poses)
        if np.iscomplexobj(residual):
            raise ValueError("complex full residual unsupported")
        r = np.asarray(residual, dtype=float)
        if (
            r.shape != (n_dof,)
            or not np.isfinite(r).all()
            or not issparse(spatial_tangent)
            or spatial_tangent.shape != (n_dof, n_dof)
            or np.iscomplexobj(spatial_tangent)
        ):
            raise ValueError("invalid full residual/sparse tangent")
        k = spatial_tangent.tocsr().astype(float, copy=False)
        if not np.isfinite(k.data).all():
            raise ValueError("nonfinite full sparse tangent")
        reduced = jac.T @ r
        tangent = (jac.T @ k @ jac).tocsr()
        cols = {node: i for i, node in enumerate(self.retained_nodes)}
        row_parts, col_parts, data_parts = [], [], []
        for item, kin in zip(self.bindings, kinematics, strict=True):
            offset_m = np.asarray(kin.current_offset_m)
            force_N = r[6 * item.slave : 6 * item.slave + 3]
            block = np.column_stack(
                [np.cross(np.cross(direction, offset_m), force_N) for direction in np.eye(3)]
            )
            j = 6 * cols[item.master] + 3
            row, col = np.nonzero(block)
            row_parts.append(j + row)
            col_parts.append(j + col)
            data_parts.append(block[row, col])
        if data_parts:
            geometric = coo_matrix(
                (
                    np.concatenate(data_parts),
                    (np.concatenate(row_parts), np.concatenate(col_parts)),
                ),
                shape=tangent.shape,
            ).tocsr()
            tangent = tangent + geometric
        tangent.sum_duplicates()
        tangent.eliminate_zeros()
        tangent.sort_indices()
        if not np.isfinite(reduced).all() or not np.isfinite(tangent.data).all():
            raise ValueError("nonfinite reduced response")
        return reduced, tangent
