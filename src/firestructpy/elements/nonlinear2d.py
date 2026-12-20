"""FS04 R01 small-displacement material-nonlinear EB element (SI)."""
from copy import deepcopy
from dataclasses import dataclass
from math import hypot, isfinite
from collections.abc import Mapping
import numpy as np
from ..model import Node
from ..materials.steel import _number
from ..sections.nonlinear import NonlinearFiberSection
from ..thermoelastic import strain_matrix

@dataclass(frozen=True)
class Station:
    id: str
    xi: float
    weight: float

@dataclass(frozen=True)
class ElementState:
    displacement: tuple
    local_displacement: tuple
    internal_force: tuple
    local_force: tuple
    tangent: tuple | None
    local_tangent: tuple | None
    sections: tuple

class NonlinearFrame2D:
    """Reference axes fixed; no geometric stiffness. Clone-owned section states."""
    def __init__(self, first, second, section, *, order=3):
        if type(first) is not Node or type(second) is not Node: raise ValueError('Node pair required')
        if type(order) is not int or not 2<=order<=8: raise ValueError('Gauss order 2..8')
        dx,dy=second.x-first.x,second.y-first.y; L=hypot(dx,dy)
        if not isfinite(L) or L<=0: raise ValueError('invalid length')
        self._length=L; c,s=dx/L,dy/L; R=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
        self._T=np.zeros((6,6)); self._T[:3,:3]=R; self._T[3:,3:]=R
        x,w=np.polynomial.legendre.leggauss(order)
        self._stations=tuple(Station(f'g{i+1}',float((a+1)/2),float(b/2)) for i,(a,b) in enumerate(zip(x,w)))
        sections=(section,)*order if type(section) is NonlinearFiberSection else tuple(section)
        if len(sections)!=order or any(type(q) is not NonlinearFiberSection or q.pending is not None or q.committed.strain!=(0.,0.) or any(f.state.T!=20 or f.state.total!=0 or f.state.stress!=0 or f.state.plastic!=0 or getattr(f.state,'creep',0)!=0 or getattr(f.state,'accumulated',0)!=0 or getattr(f.state,'Tmax',20)!=20 for f in q.committed.fibers) for q in sections):
            raise ValueError('fresh ambient sections required at every station')
        self._sections=tuple(deepcopy(q) for q in sections)
        self._pending=self._work=None
        self._committed=self._integrate(np.zeros(6),np.zeros(6),tuple(q.committed for q in self._sections),True)
    @property
    def length(self): return self._length
    @property
    def stations(self): return self._stations
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._pending
    def rollback(self):
        self._pending=self._work=None
        return self.committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no valid element trial')
        self._sections,self._committed=self._work,self._pending
        return self.rollback()
    def _integrate(self,d,dl,states,tangent):
        f=np.zeros(6); K=np.zeros((6,6)) if tangent else None
        for station,state in zip(self.stations,states):
            B=strain_matrix(self.length,station.xi); w=self.length*station.weight
            f+=w*(B.T@np.asarray(state.force))
            if tangent: K+=w*(B.T@np.asarray(state.tangent)@B)
        F=self._T.T@f; Kg=self._T.T@K@self._T if tangent else None
        if not all(np.isfinite(a).all() for a in (F,f,*((K,Kg) if tangent else ()))): raise ArithmeticError('nonfinite element response')
        vec=lambda a:tuple(map(float,a))
        mat=lambda a:tuple(vec(row) for row in a) if a is not None else None
        return ElementState(vec(d),vec(dl),vec(F),vec(f),mat(Kg),mat(K),states)
    def trial(self,displacement,temperatures,*,tangent=True):
        self.rollback()
        if type(tangent) is not bool: raise ValueError('boolean tangent required')
        d=np.array([_number(v) for v in displacement])
        if d.shape!=(6,): raise ValueError('six global displacements required')
        if not isinstance(temperatures,Mapping) or set(temperatures)!={g.id for g in self.stations}: raise ValueError('exact station temperature mapping required')
        dl=self._T@d; work=tuple(deepcopy(q) for q in self._sections); states=[]
        for g,q in zip(self.stations,work):
            e=strain_matrix(self.length,g.xi)@dl
            states.append(q.trial(*e,temperatures[g.id],tangent=tangent)); q.commit()
        result=self._integrate(d,dl,tuple(states),tangent)
        self._pending,self._work=result,work
        return result
