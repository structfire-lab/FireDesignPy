"""Zero prescribed displacement elimination and static response recovery."""
from dataclasses import dataclass
import numpy as np
from .assembly import assemble
from ..model import node_dofs
from ..elements import member_matrices


class MechanismError(ValueError):
    """Mechanism, unconnected DOF or numerically unresolved stiffness."""


@dataclass(frozen=True)
class Result:
    displacement: np.ndarray  # node x (ux,uy,rz)
    reaction: np.ndarray      # full Ku-F, including free residuals
    strain_energy: float
    K_global: np.ndarray
    applied_load: np.ndarray
    local_end_forces: np.ndarray # member x (Fx_i,Fy_i,M_i,Fx_j,Fy_j,M_j)
    free_dofs: tuple[int,...]
    scaled_condition: float


def solve(model):
    K,F = assemble(model)
    fixed = {3*r.node+r.dof for r in model.restraints}
    free = tuple(i for i in range(len(F)) if i not in fixed)
    u = np.zeros_like(F)
    condition=1.
    if free:
        ids=list(free); k=K[np.ix_(ids,ids)]; f=F[ids]
        diag=np.diag(k)
        if np.any(diag<=0):
            raise MechanismError('nonpositive free stiffness diagonal')
        scale=1/np.sqrt(diag)
        ks=scale[:,None]*k*scale[None,:]
        eig=np.linalg.eigvalsh((ks+ks.T)/2)
        if eig[0] <= 1e-12*eig[-1]:
            raise MechanismError('singular or numerically unresolved reduced stiffness')
        condition=float(eig[-1]/eig[0])
        try:
            u[ids]=scale*np.linalg.solve(ks,scale*f)
        except np.linalg.LinAlgError as exc:
            raise MechanismError('linear solve failed') from exc
    reaction=K@u-F
    end=[]
    for m in model.members:
        ids=list(node_dofs(m.start)+node_dofs(m.end))
        _,T,kl,_=member_matrices(model.nodes[m.start],model.nodes[m.end],m.section)
        end.append(kl@(T@u[ids]))
    energy=float(0.5*u@K@u)
    if not np.isfinite(u).all() or not np.isfinite(reaction).all() or not np.isfinite(energy) or not np.isfinite(end).all():
        raise ArithmeticError('nonfinite solution')
    return Result(u.reshape(-1,3),reaction.reshape(-1,3),energy,K,F.reshape(-1,3),np.asarray(end),free,condition)
