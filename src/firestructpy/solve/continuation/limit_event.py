"""R08B: constant-load uniform heating checkpoints and frozen-history load rays."""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from math import ceil
from ..nonlinear import NonlinearStructure, StructuralEquilibriumError
from ..corotational import CorotationalStructure
from ..continuation.path_control import PathError, state_error
from ..buckling import tangent_stability
from ...materials.steel import _number
from ...materials.substep import IntegrationError


def temperature(s):
    t={f.state.T for e in s.committed.elements for st in e.sections for f in st.fibers}
    if len(t)!=1: raise ValueError('uniform committed temperature required')
    return float(t.pop())


def uniform_temperature(s,T):
    return {name:{g.id:{f.id:T for f in st.fibers} for g,st in zip(gs,e.sections)} for (name,gs),e in zip(s.stations,s.committed.elements)}

@dataclass(frozen=True)
class HeatingEvent:
    status: str
    lower: float
    upper: float | None
    reason: str | None
    state: object
    trace: tuple

class StableHeating:
    """Failed upper is a numerical rejection from final lower history, not a no-root proof."""
    def __init__(self,structure,*,length,tol=.002,max_dT=100.,window=100.,resolution=.05,max_attempts=1500,max_windows=200):
        if type(structure) not in (NonlinearStructure,CorotationalStructure) or structure.pending is not None: raise ValueError('committed structure required')
        self.length,self.tol,self.max_dT,self.window,self.resolution=map(_number,(length,tol,max_dT,window,resolution))
        if not (self.length>0 and 0<self.tol<1 and self.max_dT>0 and 0<self.resolution<self.window and type(max_attempts) is int and max_attempts>=3 and type(max_windows) is int and max_windows>=1): raise ValueError('invalid heating controls')
        self.max_attempts=max_attempts;self.max_windows=max_windows
        self._s=deepcopy(structure);self._pending=self._work=None
        temperature(self._s);self._check(self._s)
    def _check(self,s):
        f=list(s.free_dofs);z=s.committed
        if f:
            scale=np.tile([1.,1.,1/self.length],len(z.displacement)//3)
            if max(abs(np.array(z.residual)[f]*scale[f]))>.001+1e-9*max(1.,max(abs(np.array(z.external_load)[f]*scale[f]))): raise ValueError('initial equilibrium required')
            v=tangent_stability(z.tangent,s.free_dofs,scale,tol=1e-12)
            if v['negative'] or v['near_zero']:raise ValueError('positive initial tangent required')
    @property
    def committed(self):return self._s.committed
    @property
    def pending(self):return self._pending
    def rollback(self):self._pending=self._work=None;return self.committed
    def commit(self):
        if self._pending is None:raise RuntimeError('no heating result')
        self._s=self._work;return self.rollback()
    def checkpoint(self,*,pending=False):
        if type(pending) is not bool:raise ValueError('boolean pending required')
        if pending and self._pending is None:raise RuntimeError('no pending checkpoint')
        return deepcopy(self._work if pending else self._s)
    def trial(self,target,*,max_iter=40):
        self.rollback();target=_number(target);work=deepcopy(self._s);lo=temperature(work)
        if target<=lo or type(max_iter) is not int or max_iter<1:raise ValueError('strict heating target and iteration controls required')
        F=work.committed.external_load;trace=[];attempts=0;windows=0;prior=None
        p={i:work.committed.displacement[i] for i in work.fixed_dofs}
        scale=np.tile([1.,1.,1/self.length],len(F)//3)
        def step(base,T,previous):
            nonlocal attempts
            if attempts>=self.max_attempts:raise PathError('attempt_budget',trace)
            attempts+=1;q=deepcopy(base);seed=None
            if previous is not None:
                a,b,d=previous;seed=np.array(base.committed.displacement)+(T-b)/(b-a)*(np.array(base.committed.displacement)-d)
            try:r=q.solve(F,uniform_temperature(q,T),prescribed=p,initial=seed,max_iter=max_iter)
            except (StructuralEquilibriumError,IntegrationError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                reason='equilibrium_failure' if isinstance(exc,(StructuralEquilibriumError,np.linalg.LinAlgError)) else 'material_or_trial_domain' if isinstance(exc,(ValueError,IntegrationError)) else 'arithmetic_failure'
                return None,(reason,type(exc).__name__,str(exc))
            if q.free_dofs:
                v=tangent_stability(r.state.tangent,q.free_dofs,scale,tol=1e-12)
                if v['negative'] or v['near_zero']:return None,('tangent_not_positive','inertia',str(v))
            q.commit();return q,None
        def interval(a,b):
            nonlocal work,prior,windows
            windows+=1
            if windows>self.max_windows:raise PathError('window_budget',trace)
            m=(a+b)/2;base=work;coarse,why=step(base,b,prior);half,whyh=step(base,m,prior)
            fine,whyf=step(half,b,(a,m,np.array(base.committed.displacement))) if half is not None else (None,whyh)
            if coarse is not None and fine is not None:
                error=state_error(coarse.committed,fine.committed,self.length)
                if max(error)<=self.tol:
                    trace.append((a,b,'accepted',error,attempts));work=fine;prior=(m,b,np.array(half.committed.displacement));self._check(work);return None
            why=why or whyh or whyf or ('error_estimate','',str(error))
            trace.append((a,b,'rejected',why[0],why[1:],attempts))
            if b-a<=self.resolution:return HeatingEvent('BRACKETED_NUMERICAL_EVENT',a,b,why[0],work.committed,tuple(trace))
            event=interval(a,m)
            return event if event is not None else interval(m,b)
        knots=[lo]+[float(k) for k in (*range(100,1200,100),750,860) if lo<k<target]+[target]
        knots=sorted(set(knots));event=None
        for a,b in zip(knots,knots[1:]):
            n=max(1,ceil((b-a)/min(self.window,self.max_dT)))
            for j in range(n):
                left=a+(b-a)*j/n;right=b if j==n-1 else a+(b-a)*(j+1)/n
                event=interval(left,right)
                if event is not None:break
            if event is not None:break
        if event is None:event=HeatingEvent('TARGET_REACHED',target,None,None,work.committed,tuple(trace))
        self._pending,self._work=event,work;return event

@dataclass(frozen=True)
class RayState:
    state: object
    load: float
    slope: float
    minimum_eigenvalue: float
    residual: float
    iterations: int


def displacement_ray(base,temperatures,direction,dof,value,*,initial=None,load=1e5,load_scale=1e5,max_iter=40):
    """Frozen history F=P*direction; prescribe one free DOF. Never commits."""
    if type(base) not in (NonlinearStructure,CorotationalStructure) or base.pending is not None:raise ValueError('committed structure required')
    free=list(base.free_dofs)
    if type(dof) is not int or dof not in free:raise ValueError('control must be free DOF')
    value,load,load_scale=map(_number,(value,load,load_scale))
    if load_scale<=0 or type(max_iter) is not int or max_iter<1:raise ValueError('ray controls')
    b=base._vector(direction);S=base._scale;other=[i for i in free if i!=dof];c=base.committed
    ray=(b*S)[free]*load_scale
    if not np.any(ray):raise ValueError('zero free load direction')
    d=base._vector(c.displacement if initial is None else initial)
    for i in base.fixed_dofs:d[i]=c.displacement[i]
    d[dof]=value;x=d/S;p=load/load_scale;work=deepcopy(base)
    def eval_(x,p,tangent):
        z=work.evaluate(x*S,b*(p*load_scale),temperatures,tangent=tangent)
        r=(np.array(z.residual)*S)[free];return z,r,float(max(abs(r)))
    for j in range(max_iter+1):
        z,r,n=eval_(x,p,True);K=np.array(z.tangent)*S[:,None]*S[None,:];mat=np.column_stack((K[np.ix_(free,other)],-ray))
        try:dx=np.linalg.solve(mat,r)
        except np.linalg.LinAlgError as ex:raise StructuralEquilibriumError('singular ray border') from ex
        if n<1e-5 and max(abs(dx))<1e-9:
            sens=np.linalg.solve(mat,-K[free,dof]/S[dof]);eig=np.linalg.eigvalsh(K[np.ix_(free,free)])
            return RayState(z,float(p*load_scale),float(sens[-1]*load_scale),float(eig[0]),n,j)
        if j==max_iter:break
        for k in range(25):
            a=2.**(-k);v=x.copy();v[other]+=a*dx[:-1];q=p+a*dx[-1]
            try:_,_,nn=eval_(v,q,False)
            except (ValueError,ArithmeticError,IntegrationError):continue
            if nn<n:x,p=v,q;break
        else:raise StructuralEquilibriumError('ray line search exhausted')
    raise StructuralEquilibriumError('ray iteration limit')
