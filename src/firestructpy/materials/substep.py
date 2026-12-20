"""R06C path refinement for R06B points; frozen-grid numerical macro tangent."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, isfinite
from .history import SteelHistoryPoint, ConcreteHistoryPoint
from .steel import _number

class IntegrationError(RuntimeError):
    pass

@dataclass(frozen=True)
class MacroResult:
    state: object
    tangent: float | None
    local_tangent: float
    fractions: tuple
    error: float
    levels: int
    derivative_error: float | None

class AdaptivePoint:
    """Linear total strain/temperature path. Global step doubling, not local LTE.
    Copy-owned point; all work on private clones, including tangent probes.
    """
    def __init__(self,point,*,tol=1e-4,max_dT=25.,max_steps=16384):
        if type(point) not in (SteelHistoryPoint,ConcreteHistoryPoint) or point.pending is not None:
            raise ValueError('committed R06B point required')
        self._point=deepcopy(point); self._pending=None; self._work=None
        self._tol=_number(tol); self._max_dT=_number(max_dT)
        if not 0<self._tol<1 or self._max_dT<=0 or type(max_steps) is not int or max_steps<2:
            raise ValueError('invalid controls')
        self._max_steps=max_steps
    @property
    def committed(self): return self._point.committed
    @property
    def pending(self): return self._pending
    def rollback(self):
        self._pending=self._work=None
        return self.committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no valid macro trial')
        self._point=self._work; self.rollback(); return self.committed
    def _grid(self,T):
        t0=self.committed.T
        knots=set(range(100,1200,100))|{750,860}
        if isinstance(self._point,ConcreteHistoryPoint): knots={k for k in knots if k<=800}|{self.committed.Tmax}
        times=[0.,1.]
        if T!=t0: times.extend((k-t0)/(T-t0) for k in knots if min(t0,T)<k<max(t0,T))
        times=sorted(set(times)); out=[]
        for a,b in zip(times,times[1:]):
            n=max(1,ceil(abs(T-t0)*(b-a)/self._max_dT))
            if len(out)+n>self._max_steps: raise IntegrationError('initial grid exceeds budget')
            out.extend(a+(b-a)*i/n for i in range(1,n)); out.append(b)
        return tuple(out)
    def _run(self,e,T,grid):
        p=deepcopy(self._point); c=self.committed
        for q in grid:
            ee=e if q==1 else c.total+(e-c.total)*q
            tt=T if q==1 else c.T+(T-c.T)*q
            # Only snap actual knot fractions, never nearby arbitrary temperatures.
            if q!=1 and T!=c.T:
                knot=round(tt)
                if q==(knot-c.T)/(T-c.T) and (knot%100==0 or knot in (750,860)): tt=float(knot)
                if isinstance(p,ConcreteHistoryPoint) and q==(c.Tmax-c.T)/(T-c.T): tt=c.Tmax
            p.trial(ee,tt); p.commit()
        return p
    def _difference(self,a,b):
        f=self._point.material.fy20 if isinstance(self._point,SteelHistoryPoint) else self._point.material.fc20
        values=[abs(a.stress-b.stress)/f,abs(a.plastic-b.plastic)/.01]
        if isinstance(self._point,SteelHistoryPoint): values.append(abs(a.accumulated-b.accumulated)/.01)
        else: values.append(abs(a.creep-b.creep)/.01)
        return max(values)
    def _tangent(self,e,T,grid,center):
        # Two resolutions, symmetric five-point derivative; reject detectable corners.
        scale=self._point.material.E20 if isinstance(self._point,SteelHistoryPoint) else self._point.material.fc20/.0025
        def derivative(h):
            sm2,sm,sp,sp2=(self._run(e+i*h,T,grid).committed.stress for i in (-2,-1,1,2))
            d=(sm2-8*sm+8*sp-sp2)/(12*h)
            left=(3*center-4*sm+sm2)/(2*h); right=(-3*center+4*sp-sp2)/(2*h)
            return d,abs(left-right)/scale
        d0,j0=derivative(2e-7); d1,j1=derivative(1e-7)
        err=max(abs(d1-d0)/scale,j1)
        if not isfinite(d1) or err>2e-5: raise IntegrationError('macro tangent unresolved or nonsmooth')
        return d1,err
    def trial(self,total,T,*,tangent=True):
        self.rollback(); e,T=_number(total),_number(T)
        if type(tangent) is not bool: raise ValueError('boolean tangent required')
        c=self.committed
        if isinstance(self._point,SteelHistoryPoint):
            if not c.T<=T<=1100: raise ValueError('steel temperature outside scope')
        elif not 20<=T<=800 or (not self._point.cooling and T<c.Tmax): raise ValueError('concrete temperature outside scope')
        grid=self._grid(T); previous=None; levels=0
        while len(grid)<=self._max_steps:
            try: work=self._run(e,T,grid)
            except (ValueError,ArithmeticError):
                # Coarse trial can exceed ascending domain; refine, never accept failure.
                previous=None
            else:
                if previous is not None:
                    err=self._difference(work.committed,previous.committed)
                    if err<=self._tol:
                        d,derr=self._tangent(e,T,grid,work.committed.stress) if tangent else (None,None)
                        result=MacroResult(work.committed,d,work.committed.tangent,grid,err,levels,derr)
                        self._work=work; self._pending=result; return result
                previous=work
            if len(grid)*2>self._max_steps: break
            grid=tuple(v for a,b in zip((0.,)+grid[:-1],grid) for v in ((a+b)/2,b)); levels+=1
        raise IntegrationError('path refinement exhausted; no pending state')
