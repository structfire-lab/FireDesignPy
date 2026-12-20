"""R08 research section equilibrium, not an element solver (SI)."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from .nonlinear import NonlinearFiberSection
from ..materials.steel import _number
from ..materials.substep import IntegrationError

class SectionEquilibriumError(RuntimeError):
    pass

@dataclass(frozen=True)
class EquilibriumResult:
    state: object
    iterations: int
    residual: tuple
    scaled_residual: float
    condition: float
    backtracks: int


def solve_section(section, temperatures, *, N, M=None, kappa=None, initial=None,
                  rtol=1e-9, atol=1e-3, max_iter=35):
    """N,M force control or N,kappa mixed control. Successful result is pending.

    Hold committed state fixed. No stiffness regularization or auto commit.
    Reject singular active tangent, including at a balanced but nonunique state.
    """
    if type(section) is not NonlinearFiberSection: raise ValueError('R07 section required')
    section.rollback()
    try:
        N=_number(N); rtol=_number(rtol); atol=_number(atol)
        if (M is None)==(kappa is None): raise ValueError('choose M or kappa')
        if not 0<rtol<1 or atol<=0 or type(max_iter) is not int or max_iter<1: raise ValueError('solver controls')
        c=section.committed; L=max(abs(f.y) for f in c.fibers)
        if not isfinite(L) or L<=0: raise ValueError('invalid length scale')
        S=np.array([1.,1/L]); active=[0,1] if M is not None else [0]
        target=np.array([N,_number(M)/L if M is not None else 0.])[active]
        e=np.array([_number(v) for v in (c.strain if initial is None else initial)])
        if e.shape!=(2,): raise ValueError('initial pair required')
        if kappa is not None: e[1]=_number(kappa)
        x=e/S; limit=atol+rtol*max(1.,float(np.max(abs(target))))
        def evaluate(x,tangent):
            r=section.trial(*(x*S),temperatures,tangent=tangent)
            residual=target-(np.array(r.force)*S)[active]
            return r,residual,float(np.max(abs(residual)))
        def stiffness(state):
            K=(np.array(state.tangent)*S[:,None]*S[None,:])[np.ix_(active,active)]
            eig=np.linalg.eigvalsh(K); high=float(eig[-1]); low=float(eig[0])
            if not np.all(np.isfinite(eig)) or high<=0 or low<=1e-12*high:
                raise SectionEquilibriumError('singular or nonpositive active tangent')
            return K,high/low
        backtracks=0
        for i in range(max_iter+1):
            state,res,norm=evaluate(x,True)
            K,cond=stiffness(state)
            if norm<=limit:
                return EquilibriumResult(state,i,tuple(float(v) for v in res),norm,cond,backtracks)
            if i==max_iter: break
            dx=np.linalg.solve(K,res)
            accepted=False
            for j in range(25):
                z=x.copy(); z[active]+=dx*2.**(-j)
                try: _,_,trial_norm=evaluate(z,False)
                except (ValueError,ArithmeticError,IntegrationError): trial_norm=float('inf')
                if trial_norm<norm*(1-1e-4*2.**(-j)) or trial_norm<=limit:
                    # A residual decrease into an open gap/plateau is not sufficient.
                    try: stiffness(evaluate(z,True)[0])
                    except (ValueError,ArithmeticError,IntegrationError,SectionEquilibriumError): continue
                    x=z; backtracks+=j; accepted=True; break
            if not accepted: raise SectionEquilibriumError('line search exhausted')
        raise SectionEquilibriumError('iteration limit')
    except Exception:
        section.rollback()
        raise
