"""R03 experimental EB frame with statically condensed axial bubble (SI)."""
from dataclasses import dataclass
import numpy as np
from ..model import node_dofs
from ..solve import MechanismError
from ..thermoelastic import ThermalModel, ThermalResult, GAUSS, strain_matrix, element


def extended_B(L, xi):
    return np.column_stack((strain_matrix(L, xi), [4*(1-2*xi)/L, 0.]))


def condensed_element(first, second, section):
    """Return L,T,Kc,hc and full 7-DOF K,h for internal recovery."""
    L,T,_,_=element(first,second,section)
    D,p,_=section.integrals(); K=np.zeros((7,7)); h=np.zeros(7)
    for xi in GAUSS:
        B=extended_B(L,xi); K+=L/2*(B.T@D@B); h+=L/2*(B.T@p)
    kb=K[6,6]; coupling=K[:6,6]
    if not np.isfinite(kb) or kb<=0: raise MechanismError('invalid bubble stiffness')
    kc=K[:6,:6]-np.outer(coupling,coupling)/kb
    hc=h[:6]-coupling*h[6]/kb
    if not all(np.isfinite(x).all() for x in (K,h,kc,hc)): raise ArithmeticError('nonfinite element')
    return L,T,kc,hc,K,h


@dataclass(frozen=True)
class CondensedResult(ThermalResult):
    bubble: np.ndarray
    bubble_residual: np.ndarray


def solve_condensed(model):
    if not isinstance(model,ThermalModel): raise ValueError('ThermalModel required')
    n=3*len(model.nodes); K=np.zeros((n,n)); H=np.zeros(n); F=np.zeros(n); data=[]
    for m in model.members:
        ids=list(node_dofs(m.start)+node_dofs(m.end))
        L,T,kc,hc,k,h=condensed_element(model.nodes[m.start],model.nodes[m.end],m.section)
        K[np.ix_(ids,ids)]+=T.T@kc@T; H[ids]+=T.T@hc
        data.append((ids,L,T,kc,hc,k,h,m.section))
    for p in model.loads: F[list(node_dofs(p.node))]+=(p.fx,p.fy,p.mz)
    if not all(np.isfinite(x).all() for x in (K,H,F)): raise ArithmeticError('nonfinite assembly')
    fixed={3*r.node+r.dof for r in model.restraints}; free=tuple(i for i in range(n) if i not in fixed); u=np.zeros(n); condition=1.
    if free:
        ids=list(free); k=K[np.ix_(ids,ids)]; diag=np.diag(k)
        if np.any(diag<=0): raise MechanismError('nonpositive reduced diagonal')
        s=1/np.sqrt(diag); ks=s[:,None]*k*s[None,:]; eig=np.linalg.eigvalsh((ks+ks.T)/2)
        if eig[0]<=1e-12*eig[-1]: raise MechanismError('mechanism or unresolved stiffness')
        condition=float(eig[-1]/eig[0])
        try: u[ids]=s*np.linalg.solve(ks,s*(F+H)[ids])
        except np.linalg.LinAlgError as exc: raise MechanismError('linear solve failed') from exc
    q=[]; hs=[]; es=[]; ss=[]; stresses=[]; energies=[]; bubbles=[]; residuals=[]
    for ids,L,T,kc,hc,k,h,section in data:
        d=T@u[ids]; b=(h[6]-k[6,:6]@d)/k[6,6]; z=np.r_[d,b]; f=k@z-h
        q.append(f[:6]); hs.append(hc); bubbles.append(b); residuals.append(f[6]); rr=[section.response(*(extended_B(L,xi)@z)) for xi in GAUSS]
        es.append([r.strain for r in rr]); ss.append([r.force for r in rr]); stresses.append(np.array([r.stress for r in rr])); energies.append(L/2*sum(r.energy_per_length for r in rr))
    R=K@u-F-H; U=float(sum(energies))
    if not all(np.isfinite(x).all() for x in (u,R,q,hs,es,ss,energies,bubbles,residuals,U)): raise ArithmeticError('nonfinite result')
    return CondensedResult(u.reshape(-1,3),R.reshape(-1,3),K,F.reshape(-1,3),H.reshape(-1,3),np.array(q),np.array(hs),np.array(es),np.array(ss),tuple(stresses),np.array(energies),U,free,condition,np.array(bubbles),np.array(residuals))
