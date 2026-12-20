"""R07 research fiber section, total strain and atomic copy-owned trials (SI)."""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, fsum
from collections.abc import Mapping
from ..materials.steel import _number
from ..materials.history import SteelHistoryPoint, ConcreteHistoryPoint
from ..materials.substep import AdaptivePoint

@dataclass(frozen=True)
class PointFiber:
    id: str
    y: float
    area: float
    point: object
    def __post_init__(self):
        if not isinstance(self.id,str) or not self.id.strip(): raise ValueError('fiber id')
        for k in ('y','area'): object.__setattr__(self,k,_number(getattr(self,k)))
        if self.area<=0: raise ValueError('positive area required')
        if type(self.point) not in (SteelHistoryPoint,ConcreteHistoryPoint,AdaptivePoint): raise ValueError('unsupported material point')
        if self.point.pending is not None: raise ValueError('pending material trial')

@dataclass(frozen=True)
class FiberResult:
    id: str
    y: float
    area: float
    state: object
    tangent: float | None
    local_tangent: float
    steps: int
    estimated_error: float

@dataclass(frozen=True)
class SectionState:
    strain: tuple
    force: tuple
    tangent: tuple | None
    fibers: tuple

class NonlinearFiberSection:
    """Fresh points only; immutable response; entire section commits by clone swap."""
    def __init__(self,fibers):
        fs=tuple(fibers)
        if not fs or any(type(f) is not PointFiber for f in fs): raise ValueError('fiber records required')
        if len({f.id for f in fs})!=len(fs): raise ValueError('duplicate id')
        if len({f.y for f in fs})<2: raise ValueError('distinct fiber ordinates required')
        self._fibers=tuple(deepcopy(f) for f in fs); self._work=None; self._pending=None
        for f in self._fibers:
            s=f.point.committed
            if (f.point.pending is not None or s.T!=20 or s.total!=0 or s.stress!=0 or s.plastic!=0
                or getattr(s,'creep',0)!=0 or getattr(s,'accumulated',0)!=0 or getattr(s,'Tmax',20)!=20):
                raise ValueError('fresh ambient points required')
        # Initial concrete tangent is compression-sided, not a two-sided derivative.
        self._committed=self._integrate((0.,0.),tuple(FiberResult(f.id,f.y,f.area,f.point.committed,f.point.committed.tangent,f.point.committed.tangent,0,0.) for f in self._fibers),True)
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._pending
    def rollback(self):
        self._pending=self._work=None
        return self._committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no valid section trial')
        self._fibers,self._committed=self._work,self._pending
        return self.rollback()
    @staticmethod
    def _integrate(e,rows,tangent):
        N=fsum(f.area*f.state.stress for f in rows); M=fsum(-f.y*f.area*f.state.stress for f in rows)
        D=None
        if tangent:
            a=fsum(f.area*f.tangent for f in rows); b=fsum(-f.y*f.area*f.tangent for f in rows); d=fsum(f.y*f.y*f.area*f.tangent for f in rows)
            D=((a,b),(b,d))
        if not all(isfinite(v) for v in (N,M,*(() if D is None else (a,b,d)))): raise ArithmeticError('nonfinite section response')
        return SectionState(e,(N,M),D,rows)
    def trial(self,epsilon0,kappa,temperatures,*,tangent=True):
        self.rollback(); e=(_number(epsilon0),_number(kappa))
        if type(tangent) is not bool: raise ValueError('boolean tangent required')
        if not isinstance(temperatures,Mapping) or set(temperatures)!={f.id for f in self._fibers}: raise ValueError('exact fiber temperature mapping required')
        temps={k:_number(v) for k,v in temperatures.items()}
        work=deepcopy(self._fibers); rows=[]
        for f in work:
            total=e[0]-f.y*e[1]; p=f.point
            if isinstance(p,AdaptivePoint):
                r=p.trial(total,temps[f.id],tangent=tangent); s=r.state; k=r.tangent; local=r.local_tangent; steps=len(r.fractions); err=r.error
            else:
                s=p.trial(total,temps[f.id]); k=s.tangent if tangent else None; local=s.tangent; steps=1; err=0.
            p.commit()
            rows.append(FiberResult(f.id,f.y,f.area,s,k,local,steps,err))
        result=self._integrate(e,tuple(rows),tangent)
        self._work,self._pending=work,result
        return result
