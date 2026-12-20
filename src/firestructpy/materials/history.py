"""R06B uniaxial ascending-envelope history candidates, not empirical validation."""
from dataclasses import dataclass
from math import isfinite, ulp
from .steel import SteelEnvelope, thermal_strain as steel_thermal, _number
from .concrete import ConcreteEnvelope, thermal_strain_relative, cooling_properties

class _Transaction:
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._pending
    def rollback(self):
        self._pending=None
        return self._committed
    def commit(self):
        if self._pending is None: raise RuntimeError('no valid trial')
        self._committed=self._pending; self._pending=None
        return self._committed

@dataclass(frozen=True)
class SteelState:
    T: float
    total: float
    thermal: float
    stress: float
    tangent: float
    plastic: float
    accumulated: float
    branch: str

class SteelHistoryPoint(_Transaction):
    """Temperature-dependent isotropic hardening; first heating, no softening."""
    def __init__(self,fy20,E20=210e9):
        self.material=SteelEnvelope(fy20,E20)
        self._committed=SteelState(20.,0.,0.,0.,self.material.E20,0.,0.,'elastic')
        self._pending=None
    def trial(self,total,T):
        self._pending=None; c=self.committed; e,T=_number(total),_number(T)
        if not c.T<=T<=1100: raise ValueError('steel cooling or temperature out of scope')
        m=self.material; p=m.properties(T); th=steel_thermal(T); mech=e-th
        if abs(mech)>.15: raise ValueError('steel strain limit')
        trial=p.E*(mech-c.plastic); mag=abs(trial); sign=-1. if trial<0 else 1.
        # Equivalent monotonic strain = accumulated old plastic + elastic predictor strain.
        q=c.accumulated+mag/p.E
        r=m.evaluate(min(q,.02),T)
        if mag<=r.stress:
            s,k,pl,a,branch=trial,p.E,c.plastic,c.accumulated,'elastic'
        else:
            dl=(mag-r.stress)/p.E
            s,k,pl,a,branch=sign*r.stress,r.tangent,c.plastic+sign*dl,c.accumulated+dl,'plastic'
        if a>.15: raise ValueError('accumulated plastic limit')
        if not all(isfinite(x) for x in (s,k,pl,a)): raise ArithmeticError('nonfinite steel state')
        self._pending=SteelState(T,e,th,s,k,pl,a,branch)
        return self._pending

@dataclass(frozen=True)
class ConcreteHistoryState:
    T: float
    Tmax: float
    total: float
    thermal: float
    stress: float
    tangent: float
    creep: float
    plastic: float
    delta_phi: float
    branch: str

class ConcreteHistoryPoint(_Transaction):
    """Irreversible compressive residual strain + end-stress ETC; optional cooling hypothesis."""
    def __init__(self,fc20,*,cooling=False):
        self.material=ConcreteEnvelope(fc20,'ETC_EXACT')
        if type(cooling) is not bool: raise ValueError('explicit boolean cooling option required')
        self.cooling=cooling
        self._committed=ConcreteHistoryState(20.,20.,0.,0.,0.,self.material.evaluate(0.,20).tangent,0.,0.,0.,'open')
        self._pending=None
    @staticmethod
    def _yield_r(a,p):
        if a==0: return 0.
        if a>p/3+8*ulp(p/3): raise ValueError('residual strain outside ascending capacity')
        if a>=p/3: return 1.
        lo,hi=(2*a/p)**.25,min(1.,(3*a/p)**.25)
        for _ in range(64):
            r=(lo+hi)/2
            if p*r**4/(2+r**3)<a: lo=r
            else: hi=r
            if hi-lo<=4*ulp(hi): break
        return (lo+hi)/2
    def trial(self,total,T):
        self._pending=None; c=self.committed; e,T=_number(total),_number(T)
        if not 20<=T<=800 or (not self.cooling and T<c.Tmax): raise ValueError('concrete temperature/cooling outside scope')
        m=self.material; mx=max(c.Tmax,T); p=m.properties(mx); f=m.fc20
        dp=p.phi-m.properties(c.Tmax).phi
        if dp<0: raise ArithmeticError('negative creep increment')
        scale=1. if T==mx else cooling_properties(T,mx)[0]/(p.fc/f)
        fc=p.fc*scale; E=1.5*fc/p.minimum_peak; peak=p.implicit_peak
        th=thermal_strain_relative(T); b=-(e-th-c.creep); a=-c.plastic
        # Elastic prediction includes implicit end-stress creep increment.
        compliance=1/E+dp/f
        s_trial=(b-a)/compliance
        if s_trial<=0:
            s,kt,branch=0.,1/compliance if s_trial==0 else 0.,'open'
        else:
            ry=self._yield_r(a,peak); y=fc*3*ry/(2+ry**3)
            if s_trial<=y:
                s,kt,branch=s_trial,1/compliance,'elastic_cycle'
            else:
                # Exact envelope at Tmax scaled on cooling, peak strain unchanged.
                # w = r(2 mu+r^3)/(2+r^3), including end-stress creep.
                mu=p.minimum_peak/peak+1.5*dp*fc/(f*peak)
                w=b/peak; wmax=(1+2*mu)/3
                if w>wmax+8*ulp(wmax): raise ValueError('concrete postpeak not qualified')
                if abs(w-wmax)<=8*ulp(wmax): r=1.
                else:
                    lo,hi=w,min(1.,w/mu)
                    for _ in range(64):
                        r=(lo+hi)/2
                        if r*(2*mu+r**3)/(2+r**3)<w: lo=r
                        else: hi=r
                        if hi-lo<=4*ulp(hi): break
                    r=(lo+hi)/2
                if abs(r*(2*mu+r**3)/(2+r**3)-w)>max(2e-14*w,8*ulp(w)): raise ArithmeticError('inverse residual')
                s=fc*3*r/(2+r**3); a=max(a,peak*r**4/(2+r**3)); ki=6*fc/peak*(1-r**3)/(2+r**3)**2
                kt=ki/(1-(p.phi/scale-dp)*ki/f); branch='envelope'
        # Gernay and Franssen (2012), Eq. (8). Here s is the positive end-stress
        # magnitude. Only the increase in the maximum-temperature coefficient contributes.
        creep=c.creep-s/f*dp
        if s>0 and abs(e-th-creep+a+s/E)>1e-12: raise ArithmeticError('strain decomposition')
        if not all(isfinite(x) for x in (s,kt,a,creep)): raise ArithmeticError('nonfinite concrete state')
        self._pending=ConcreteHistoryState(T,mx,e,th,-s,kt,creep,-a,dp,branch)
        return self._pending
