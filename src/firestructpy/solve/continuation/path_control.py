"""R07 atomic global path integration, local endpoint step-doubling (SI)."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from collections.abc import Mapping
import numpy as np
from ..nonlinear import NonlinearStructure, StructuralEquilibriumError
from ..corotational import CorotationalStructure
from ..buckling import tangent_stability
from ...materials.steel import _number
from ...materials.substep import IntegrationError

class PathError(RuntimeError):
    def __init__(self,reason,trace):
        super().__init__(reason); self.reason=reason; self.trace=tuple(trace)

@dataclass(frozen=True)
class PathResult:
    state: object
    fractions: tuple
    trace: tuple
    attempts: int
    max_estimate: float


def state_error(a,b,length):
    """Fixed engineering scales; not relative error to a small response."""
    ds=float(np.max(abs(np.asarray(a.displacement)-b.displacement)*np.tile([1/length,1/length,1.],len(a.displacement)//3)))
    stress=history=resultant=0.
    for x,y in zip(a.elements,b.elements):
        for u,v in zip(x.sections,y.sections):
            resultant=max(resultant,abs(u.force[0]-v.force[0])/1e6,abs(u.force[1]-v.force[1])/(1e6*length))
            for f,g in zip(u.fibers,v.fibers):
                stress=max(stress,abs(f.state.stress-g.state.stress)/1e8)
                for k in ('plastic','creep','accumulated'):
                    history=max(history,abs(getattr(f.state,k,0.)-getattr(g.state,k,0.))/.01)
    return ds,resultant,stress,history

class GlobalPath:
    """Copy-owned structure; linear external loads, support DOFs and fiber T.
    Two half steps accepted, compared to one full step. No global error bound.
    """
    def __init__(self,structure,*,length,tol=2e-3,max_dT=50.,max_fraction=.25,min_fraction=1/4096,max_attempts=4096,require_stable=True):
        if type(structure) not in (NonlinearStructure,CorotationalStructure) or structure.pending is not None: raise ValueError('committed structure required')
        self.length,self.tol,self.max_dT,self.max_fraction,self.min_fraction=map(_number,(length,tol,max_dT,max_fraction,min_fraction))
        if not (self.length>0 and 0<self.tol<1 and self.max_dT>0 and 0<self.min_fraction<self.max_fraction<=1 and type(max_attempts) is int and max_attempts>=3 and type(require_stable) is bool): raise ValueError('invalid path controls')
        self.max_attempts=max_attempts; self.require_stable=require_stable
        self._s=deepcopy(structure); self._pending=self._work=None
    @property
    def committed(self): return self._s.committed
    @property
    def pending(self): return self._pending
    def rollback(self): self._pending=self._work=None; return self.committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no accepted path')
        self._s=self._work; return self.rollback()
    def trial(self,loads,temperatures,*,prescribed=None,max_iter=40):
        self.rollback(); c=self.committed; F0=np.array(c.external_load); F1=np.array([_number(v) for v in loads]); fixed=self._s.fixed_dofs
        if F1.shape!=F0.shape or type(max_iter) is not int or max_iter<1: raise ValueError('path inputs')
        p0={i:c.displacement[i] for i in fixed}; p1=p0 if prescribed is None else prescribed
        if not isinstance(p1,Mapping) or set(p1)!=set(p0) or any(type(k) is not int for k in p1): raise ValueError('prescribed mapping')
        p1={i:_number(v) for i,v in p1.items()}
        t0={name:{g.id:{f.id:f.state.T for f in st.fibers} for g,st in zip(gs,el.sections)} for (name,gs),el in zip(self._s.stations,c.elements)}
        def validate(a,b):
            if not isinstance(b,Mapping) or set(a)!=set(b): raise ValueError('temperature mapping')
        validate(t0,temperatures); t1={}; knots={0.,1.}; dt=0.
        for e,gs in t0.items():
            validate(gs,temperatures[e]); t1[e]={}
            for g,fs in gs.items():
                validate(fs,temperatures[e][g]); t1[e][g]={}
                for f,v in fs.items():
                    w=_number(temperatures[e][g][f]); t1[e][g][f]=w; dt=max(dt,abs(w-v))
                    if w!=v: knots.update((k-v)/(w-v) for k in (*range(100,1200,100),750,860) if min(v,w)<k<max(v,w))
        def lerp(a,b,q): return b if q==1 else a+(b-a)*q
        def inputs(q):
            ts={e:{g:{f:lerp(v,t1[e][g][f],q) for f,v in fs.items()} for g,fs in gs.items()} for e,gs in t0.items()}
            return F1 if q==1 else F0+(F1-F0)*q,ts,{i:lerp(v,p1[i],q) for i,v in p0.items()}
        trace=[]; accepted=[]; attempts=0; maxerr=0.
        def step(base,q,prior=None):
            nonlocal attempts
            if attempts>=self.max_attempts: raise PathError('attempt_budget',trace)
            attempts+=1; s=deepcopy(base); F,T,p=inputs(q); seed=None
            if prior is not None:
                r0,r1,d0=prior
                if r1>r0: seed=np.array(base.committed.displacement)+(q-r1)/(r1-r0)*(np.array(base.committed.displacement)-d0)
            try:
                r=s.solve(F,T,prescribed=p,initial=seed,max_iter=max_iter)
            except (StructuralEquilibriumError,IntegrationError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                return None,('equilibrium_failure' if isinstance(exc,(StructuralEquilibriumError,np.linalg.LinAlgError)) else 'material_or_trial_domain' if isinstance(exc,(ValueError,IntegrationError)) else 'arithmetic_failure',type(exc).__name__,str(exc))
            if self.require_stable and s.free_dofs:
                inertia=tangent_stability(r.state.tangent,s.free_dofs,np.tile([1.,1.,1/self.length],len(F)//3),tol=1e-12)
                if inertia['negative'] or inertia['near_zero']: return None,('tangent_not_positive','inertia',str(inertia))
            s.commit(); return s,None
        def interval(base,a,b,prior):
            nonlocal maxerr
            m=(a+b)/2; coarse,why=step(base,b,prior); half,whyh=step(base,m,prior)
            fine,whyf=step(half,b,(a,m,np.array(base.committed.displacement))) if half is not None else (None,whyh)
            error=None
            if coarse is not None and fine is not None:
                error=state_error(coarse.committed,fine.committed,self.length)
                if max(error)<=self.tol:
                    trace.append((a,b,'accepted',error)); accepted.extend((m,b)); maxerr=max(maxerr,max(error)); return fine,(m,b,np.array(half.committed.displacement))
            why=why or whyh or whyf or ('error_estimate','',str(error)); trace.append((a,b,'split',why))
            if (b-a)/2<self.min_fraction: raise PathError(why[0],trace)
            left,p=interval(base,a,m,prior); return interval(left,m,b,p)
        work=deepcopy(self._s); prior=None; bounds=[]
        for k in sorted(knots):
            if not bounds or k-bounds[-1]>1e-14: bounds.append(k)
        bounds[-1]=1.
        for a,b in zip(bounds,bounds[1:]):
            n=max(1,ceil((b-a)*dt/self.max_dT),ceil((b-a)/self.max_fraction))
            for j in range(n):
                lo=a+(b-a)*j/n; hi=b if j==n-1 else a+(b-a)*(j+1)/n
                work,prior=interval(work,lo,hi,prior)
        result=PathResult(work.committed,tuple(accepted),tuple(trace),attempts,maxerr); self._work,self._pending=work,result; return result
