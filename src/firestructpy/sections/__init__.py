"""FS02 experimental section integration; SI, constant E and alpha only."""
from dataclasses import dataclass
from math import sqrt
import numpy as np
from ..model import real

@dataclass(frozen=True)
class Fiber:
    id: str
    y: float
    area: float
    E: float
    alpha: float
    temperature: float
    reference_temperature: float

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError('fiber id must be nonempty text')
        for key in ('y','area','E','alpha','temperature','reference_temperature'):
            object.__setattr__(self,key,real(getattr(self,key)))
        if self.area <= 0 or self.E <= 0:
            raise ValueError('positive area and E required')
        if min(self.temperature,self.reference_temperature) < -273.15:
            raise ValueError('temperature below absolute zero')

@dataclass(frozen=True)
class SectionResponse:
    strain: np.ndarray
    stress: np.ndarray
    mechanical_strain: np.ndarray
    force: np.ndarray
    energy_per_length: float

@dataclass(frozen=True)
class FiberSection:
    fibers: tuple[Fiber,...]

    def __post_init__(self):
        fs=tuple(self.fibers)
        if not fs or not all(isinstance(f,Fiber) for f in fs):
            raise ValueError('fiber records required')
        if len({f.id for f in fs}) != len(fs):
            raise ValueError('duplicate fiber id')
        object.__setattr__(self,'fibers',fs)
        D,_,_=self.integrals()
        self._scale(D)

    def _arrays(self):
        b=np.array([[1.,-f.y] for f in self.fibers])
        ea=np.array([f.E*f.area for f in self.fibers])
        th=np.array([f.alpha*(f.temperature-f.reference_temperature) for f in self.fibers])
        if not all(np.isfinite(v).all() for v in (b,ea,th)) or np.any(ea<=0):
            raise ValueError('invalid fiber products')
        return b,ea,th

    def integrals(self):
        """D, thermal generalized force, integral EA*thermal_strain**2."""
        b,ea,th=self._arrays()
        D=b.T@(ea[:,None]*b); p=b.T@(ea*th); h=float(ea@(th*th))
        if not all(np.isfinite(v).all() for v in (D,p,h)):
            raise ValueError('nonfinite section integrals')
        return D,p,h

    @staticmethod
    def _scale(D):
        diag=np.diag(D)
        if np.any(diag<=0): raise ValueError('degenerate section')
        s=1/np.sqrt(diag); k=s[:,None]*D*s[None,:]
        eig=np.linalg.eigvalsh(k)
        if eig[0]<=1e-12*eig[-1]: raise ValueError('degenerate or unresolved section')
        return s,k

    def free_strain(self):
        D,p,_=self.integrals(); s,k=self._scale(D)
        return s*np.linalg.solve(k,s*p)

    def response(self,epsilon0,kappa):
        e=np.array([real(epsilon0),real(kappa)])
        b,ea,th=self._arrays(); mech=b@e-th
        stress=np.array([f.E for f in self.fibers])*mech
        force=b.T@(ea*mech); energy=float(.5*ea@(mech*mech))
        if not all(np.isfinite(v).all() for v in (mech,stress,force,energy)):
            raise ArithmeticError('nonfinite section response')
        return SectionResponse(e,stress,mech,force,energy)


def rectangular_layer(prefix,width,lo,hi,E,alpha,T0,gradient,Tref,*,divisions=1,rule='gauss2'):
    """Constant properties, T(y)=T0+gradient*y; point fibers per sublayer."""
    if not isinstance(prefix,str) or not prefix.strip(): raise ValueError('invalid prefix')
    width,lo,hi,E,alpha,T0,gradient,Tref=map(real,(width,lo,hi,E,alpha,T0,gradient,Tref))
    if width<=0 or hi<=lo or E<=0: raise ValueError('invalid layer geometry or E')
    if isinstance(divisions,bool) or not isinstance(divisions,int) or divisions<1: raise ValueError('positive integer divisions required')
    if rule not in ('gauss2','midpoint'): raise ValueError('unsupported quadrature')
    if min(T0+gradient*lo,T0+gradient*hi,Tref)<-273.15: raise ValueError('temperature below absolute zero')
    points=(-1/sqrt(3),1/sqrt(3)) if rule=='gauss2' else (0.,)
    dy=(hi-lo)/divisions
    return tuple(Fiber(f'{prefix}:{i}:{j}',y,width*dy/len(points),E,alpha,T0+gradient*y,Tref)
                 for i in range(divisions) for j,xi in enumerate(points)
                 for y in (lo+(i+.5+xi/2)*dy,))
