"""FS04 R02 dense small-displacement structural equilibrium (research only)."""
from copy import deepcopy
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
from ..model import Node, Restraint, index, node_dofs
from ..materials.steel import _number
from ..materials.substep import IntegrationError
from ..sections.nonlinear import NonlinearFiberSection
from ..elements.nonlinear2d import NonlinearFrame2D

class StructuralEquilibriumError(RuntimeError):
    """Numerical failure, not a physical failure or fire resistance criterion."""

@dataclass(frozen=True)
class NonlinearMember:
    id: str
    start: int
    end: int
    section: object
    order: int=3
    def __post_init__(self):
        if not isinstance(self.id,str) or not self.id.strip(): raise ValueError('member id required')
        for k in ('start','end'): object.__setattr__(self,k,index(getattr(self,k)))
        if self.start==self.end: raise ValueError('distinct endpoints required')

@dataclass(frozen=True)
class StructuralState:
    displacement: tuple
    external_load: tuple
    internal_force: tuple
    residual: tuple
    reaction: tuple
    tangent: tuple | None
    elements: tuple

@dataclass(frozen=True)
class StaticStep:
    state: StructuralState
    iterations: int
    backtracks: int
    scaled_residual: float
    scaled_correction: float
    condition: float

class NonlinearStructure:
    """Fresh elements, fixed topology. Only converged solve can publish a commit."""
    def __init__(self,nodes,members,restraints):
        nodes,members,restraints=tuple(nodes),tuple(members),tuple(restraints)
        if not nodes or not members or any(type(n) is not Node for n in nodes) or any(type(m) is not NonlinearMember for m in members) or any(type(r) is not Restraint for r in restraints): raise ValueError('invalid topology')
        if len({m.id for m in members})!=len(members) or len(set(restraints))!=len(restraints): raise ValueError('duplicate member or restraint')
        if any(max(m.start,m.end)>=len(nodes) for m in members) or any(r.node>=len(nodes) for r in restraints): raise ValueError('node out of range')
        self._ids=tuple(m.id for m in members); self._dofs=tuple(node_dofs(m.start)+node_dofs(m.end) for m in members)
        self._elements=tuple(NonlinearFrame2D(nodes[m.start],nodes[m.end],m.section,order=m.order) for m in members)
        self._size=3*len(nodes); self._fixed=tuple(sorted(3*r.node+r.dof for r in restraints)); self._free=tuple(i for i in range(self._size) if i not in self._fixed)
        self._scale=np.tile([1.,1.,1./max(q.length for q in self._elements)],len(nodes))
        self._pending=self._work=None
        z=np.zeros(self._size); self._committed=self._assemble(z,z,tuple(q.committed for q in self._elements),True)
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._pending
    @property
    def fixed_dofs(self): return self._fixed
    @property
    def free_dofs(self): return self._free
    @property
    def stations(self): return tuple((k,q.stations) for k,q in zip(self._ids,self._elements))
    def rollback(self):
        self._pending=self._work=None
        return self.committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no converged structural trial')
        self._elements,self._committed=self._work,self._pending.state
        return self.rollback()
    def _vector(self,values):
        v=np.array([_number(x) for x in values]);
        if v.shape!=(self._size,): raise ValueError('full nodal vector required')
        return v
    def _assemble(self,d,F,states,tangent):
        f=np.zeros(self._size); K=np.zeros((self._size,self._size)) if tangent else None
        for ids,r in zip(self._dofs,states):
            i=list(ids); f[i]+=r.internal_force
            if tangent: K[np.ix_(i,i)]+=r.tangent
        residual=F-f; reaction=np.zeros_like(f); reaction[list(self._fixed)]=-residual[list(self._fixed)]
        if not all(np.isfinite(a).all() for a in (d,F,f,residual,reaction,*((K,) if tangent else ()))): raise ArithmeticError('nonfinite structural state')
        v=lambda a:tuple(map(float,a))
        return StructuralState(v(d),v(F),v(f),v(residual),v(reaction),tuple(v(row) for row in K) if tangent else None,states)
    def _evaluate(self,d,F,temperatures,tangent):
        if not isinstance(temperatures,Mapping) or set(temperatures)!=set(self._ids): raise ValueError('exact element temperature mapping required')
        work=tuple(deepcopy(q) for q in self._elements); states=[]
        for name,ids,q in zip(self._ids,self._dofs,work):
            states.append(q.trial(d[list(ids)],temperatures[name],tangent=tangent)); q.commit()
        return self._assemble(d,F,tuple(states),tangent),work
    def evaluate(self,displacement,loads,temperatures,*,tangent=True):
        """Diagnostic assembly; deliberately never committable (arbitrary displacement)."""
        self.rollback()
        if type(tangent) is not bool: raise ValueError('boolean tangent required')
        return self._evaluate(self._vector(displacement),self._vector(loads),temperatures,tangent)[0]
    def solve(self,loads,temperatures,*,prescribed=None,initial=None,rtol=1e-9,atol=1e-3,utol=1e-10,max_iter=40):
        """Absolute loads and support displacements. No automatic step subdivision."""
        self.rollback()
        try:
            F=self._vector(loads); rtol,atol,utol=map(_number,(rtol,atol,utol))
            if not 0<rtol<1 or atol<=0 or not 0<utol<1 or type(max_iter) is not int or max_iter<1: raise ValueError('solver controls')
            p={i:0. for i in self._fixed} if prescribed is None else prescribed
            if not isinstance(p,Mapping) or any(type(k) is not int for k in p) or set(p)!=set(self._fixed): raise ValueError('exact prescribed DOF mapping required')
            d=self._vector(self.committed.displacement if initial is None else initial)
            for i in self._fixed: d[i]=_number(p[i])
            S=self._scale; x=d/S; free=list(self._free); limit=atol+rtol*max(1.,float(np.max(abs((F*S)[free]))) if free else 0.)
            norm=lambda a:float(np.max(abs(a))) if len(a) else 0.
            def evaluate(x,tangent):
                state,work=self._evaluate(x*S,F,temperatures,tangent)
                r=(np.asarray(state.residual)*S)[free]
                return state,work,r,norm(r)
            def correction(state,r):
                if not free: return np.empty(0),1.
                K=(np.array(state.tangent)*S[:,None]*S[None,:])[np.ix_(free,free)]
                sv=np.linalg.svd(K,compute_uv=False)
                if not np.isfinite(sv).all() or sv[0]<=0 or sv[-1]<=1e-12*sv[0]: raise StructuralEquilibriumError('singular free tangent')
                return np.linalg.solve(K,r),float(sv[0]/sv[-1])
            backtracks=0
            for i in range(max_iter+1):
                state,work,r,n=evaluate(x,True); dx,cond=correction(state,r); dn=norm(dx)
                if n<=limit and dn<=utol*(1+norm(x[free])):
                    result=StaticStep(state,i,backtracks,n,dn,cond); self._pending,self._work=result,work; return result
                if i==max_iter: break
                accepted=False
                for j in range(25):
                    z=x.copy(); z[free]+=dx*2.**(-j)
                    try: _,_,_,nn=evaluate(z,False)
                    except (ValueError,ArithmeticError,IntegrationError): continue
                    if nn<n*(1-1e-4*2.**(-j)) or nn<=limit:
                        try:
                            st,_,rr,_=evaluate(z,True); correction(st,rr)
                        except (ValueError,ArithmeticError,IntegrationError,StructuralEquilibriumError,np.linalg.LinAlgError): continue
                        x=z; backtracks+=j; accepted=True; break
                if not accepted: raise StructuralEquilibriumError('line search exhausted')
            raise StructuralEquilibriumError('iteration limit')
        except Exception:
            self.rollback(); raise
