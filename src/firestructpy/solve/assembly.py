"""Dense global assembly without any external structural analysis runtime."""
import numpy as np
from ..model import node_dofs
from ..elements import member_matrices


def assemble(model):
    nd = 3*len(model.nodes)
    K,F = np.zeros((nd,nd)),np.zeros(nd)
    for member in model.members:
        ids = node_dofs(member.start)+node_dofs(member.end)
        _,_,_,kg = member_matrices(model.nodes[member.start], model.nodes[member.end], member.section)
        K[np.ix_(ids,ids)] += kg
    for load in model.loads:
        F[list(node_dofs(load.node))] += (load.fx,load.fy,load.mz)
    if not np.isfinite(K).all() or not np.isfinite(F).all():
        raise ValueError('nonfinite assembled system')
    return K,F
