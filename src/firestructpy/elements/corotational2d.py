"""FS04 R03 objective chord frame; small local deformation, finite chord rotation."""
from copy import deepcopy
from dataclasses import dataclass
from math import atan2, hypot, pi
from collections.abc import Mapping
import numpy as np
from .nonlinear2d import NonlinearFrame2D, ElementState
from ..materials.steel import _number
from ..thermoelastic import strain_matrix

# Basic coordinates: chord extension, end rotations relative to chord.
P=np.eye(6)[:,[3,2,5]]
H=np.array([[-1.,0.,0.,1.,0.,0.],[0.,-1.,0.,0.,1.,0.]])

@dataclass(frozen=True)
class CorotationalState(ElementState):
    basic_deformation: tuple
    basic_force: tuple
    basic_tangent: tuple | None
    material_tangent: tuple | None
    geometric_tangent: tuple | None
    chord_length: float
    chord_rotation: float

class CorotationalFrame2D(NonlinearFrame2D):
    """Reference-length EB basic interpolation; no internal bow/stretch coupling."""
    def __init__(self,first,second,section,*,order=3):
        super().__init__(first,second,section,order=order)
        self._chord=np.array([second.x-first.x,second.y-first.y])
        self._n0=self._chord/self.length
        self._committed=self._response(np.zeros(6),self._kinematics(np.zeros(6)),tuple(q.committed for q in self._sections),True)

    def _kinematics(self,d):
        h=self._chord+H@d; l=hypot(*h)
        if not np.isfinite(l) or l<=1e-8*self.length: raise ValueError('collapsed chord')
        n=h/l; t=np.array([-n[1],n[0]])
        a=atan2(self._n0[0]*n[1]-self._n0[1]*n[0],self._n0@n)
        if abs(a)>=pi-1e-8: raise ValueError('chord angle branch cut')
        # Rationalized extension avoids subtractive cancellation near reference length.
        dh=H@d; delta=(2*(self._chord@dh)+dh@dh)/(l+self.length)
        q=np.array([delta,d[2]-a,d[5]-a])
        if max(abs(q[1:]))>.35: raise ValueError('local rotation outside research domain')
        J=np.vstack((n@H,-t@H/l,-t@H/l)); J[1,2]+=1; J[2,5]+=1
        Hl=H.T@np.outer(t,t)@H/l
        Ha=-H.T@(np.outer(n,t)+np.outer(t,n))@H/l**2
        return q,J,Hl,Ha,l,a,n,t

    def _response(self,d,kin,states,tangent):
        q,J,Hl,Ha,l,a,n,t=kin; p=np.zeros(3); k=np.zeros((3,3)) if tangent else None
        for g,s in zip(self.stations,states):
            B=strain_matrix(self.length,g.xi)@P; w=self.length*g.weight
            p+=w*(B.T@np.asarray(s.force))
            if tangent: k+=w*(B.T@np.asarray(s.tangent)@B)
        f=J.T@p; R=np.array([[*n,0.],[*t,0.],[0.,0.,1.]])
        Q=np.kron(np.eye(2),R)
        Km=J.T@k@J if tangent else None
        Kg=p[0]*Hl-(p[1]+p[2])*Ha if tangent else None
        K=Km+Kg if tangent else None
        if not all(np.isfinite(v).all() for v in (q,p,f,*((k,Km,Kg,K) if tangent else ()))): raise ArithmeticError('nonfinite corotational response')
        vec=lambda x:tuple(map(float,x))
        mat=lambda x:tuple(vec(row) for row in x) if x is not None else None
        return CorotationalState(vec(d),vec(P@q),vec(f),vec(Q@f),mat(K),mat(Q@K@Q.T if tangent else None),states,vec(q),vec(p),mat(k),mat(Km),mat(Kg),l,a)

    def trial(self,displacement,temperatures,*,tangent=True):
        self.rollback()
        if type(tangent) is not bool: raise ValueError('boolean tangent required')
        d=np.array([_number(v) for v in displacement])
        if d.shape!=(6,): raise ValueError('six global displacements required')
        if not isinstance(temperatures,Mapping) or set(temperatures)!={g.id for g in self.stations}: raise ValueError('exact station temperature mapping required')
        kin=self._kinematics(d); work=tuple(deepcopy(q) for q in self._sections); states=[]
        for g,s in zip(self.stations,work):
            e=strain_matrix(self.length,g.xi)@P@kin[0]
            states.append(s.trial(*e,temperatures[g.id],tangent=tangent)); s.commit()
        result=self._response(d,kin,tuple(states),tangent)
        self._pending,self._work=result,work
        return result
