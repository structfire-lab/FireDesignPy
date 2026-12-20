"""Bounded ETC-Exact ascending integrator; not a physical unloading/cooling law."""
from dataclasses import dataclass
from math import isfinite, ulp
from .concrete import ConcreteEnvelope, number, temperature, thermal_strain_relative

@dataclass(frozen=True)
class CreepHistory:
    Tmax: float=20.
    creep: float=0.
    def __post_init__(self):
        object.__setattr__(self,'Tmax',temperature(self.Tmax,20,800))
        v=number(self.creep)
        if v>0: raise ValueError('compressive creep must be nonpositive')
        object.__setattr__(self,'creep',v)


def accumulate_prescribed(fc20,old,T,stress):
    """Arithmetic only: prescribed stress, including cooling/reheat, no stress law."""
    m=ConcreteEnvelope(fc20,'ETC_EXACT'); T=temperature(T,20,800); stress=number(stress)
    if not isinstance(old,CreepHistory): raise ValueError('history required')
    mx=max(old.Tmax,T); dp=m.properties(mx).phi-m.properties(old.Tmax).phi
    if dp<0: raise ArithmeticError('nonmonotone phi')
    # Gernay and Franssen (2012), 4.3, Eq. (8). The first-heating trial
    # passes end stress. This helper accepts a prescribed stress in Pa.
    inc=min(stress,0.)/m.fc20*dp
    return CreepHistory(mx,old.creep+inc),dp,inc

@dataclass(frozen=True)
class ETCState:
    T: float
    history: CreepHistory
    total_strain: float
    thermal_strain: float
    instantaneous_strain: float
    stress: float
    tangent: float
    delta_phi: float
    delta_creep: float
    residual: float
    iterations: int


class ETCPoint:
    """Single point; trial always from committed state; failed trial invalidates pending."""
    def __init__(self,fc20):
        self._material=ConcreteEnvelope(fc20,'ETC_EXACT')
        self._committed=ETCState(20.,CreepHistory(),0.,0.,0.,0.,self._material.evaluate(0.,20).tangent,0.,0.,0.,0)
        self._trial=None
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._trial
    @property
    def fc20(self): return self._material.fc20
    def rollback(self):
        self._trial=None
        return self._committed
    def commit(self):
        if self._trial is None: raise RuntimeError('no valid trial')
        self._committed=self._trial; self._trial=None
        return self._committed
    def trial(self,total_strain,T):
        self._trial=None
        e=number(total_strain); T=temperature(T,20,800); c=self._committed; m=self._material
        if T<c.history.Tmax: raise ValueError('cooling/reheating stress law not qualified')
        if T==c.T and c.stress<0 and e>c.total_strain: raise ValueError('isothermal unloading not qualified')
        p=m.properties(T); ph0=m.properties(c.history.Tmax).phi; dp=p.phi-ph0
        if dp<0: raise ArithmeticError('nonmonotone phi')
        th=thermal_strain_relative(T); base=e-th-c.history.creep; it=0
        if base>=0:
            stress=0.; inst=base; kt=m.evaluate(0.,T).tangent if base==0 else 0.
        else:
            # Eliminate end-stress creep increment: w=r*(2*mu+r^3)/(2+r^3).
            # For first heating phi(T)-delta_phi=phi(Tmax_committed).
            k=p.fc/m.fc20; peak=p.implicit_peak; mu=1-1.5*ph0*k/peak
            if not 0<mu<=1: raise ArithmeticError('nonmonotone inverse')
            w=-base/peak; wmax=(1+2*mu)/3
            if w>wmax+8*ulp(wmax): raise ValueError('postpeak ETC not qualified')
            if abs(w-wmax)<=8*ulp(wmax): r=1.
            elif mu==1: r=w
            else:
                lo,hi=w,min(1.,w/mu)
                for it in range(1,65):
                    r=(lo+hi)/2; v=r*(2*mu+r**3)/(2+r**3)
                    if v<w: lo=r
                    else: hi=r
                    if hi-lo<=4*ulp(hi): break
                r=(lo+hi)/2
            if abs(r*(2*mu+r**3)/(2+r**3)-w)>max(2e-14*w,8*ulp(w)): raise ArithmeticError('local inverse failed')
            den=2+r**3; stress=-p.fc*3*r/den
            inst=base-stress/m.fc20*dp
            # Instantaneous tangent from independent already-qualified envelope.
            response=m.evaluate(inst,T); kt=response.tangent
            if abs(response.stress-stress)/m.fc20>1e-12: raise ArithmeticError('local stress equilibrium failed')
        history,_,inc=accumulate_prescribed(m.fc20,c.history,T,stress)
        residual=inst-(e-th-history.creep)
        alg=kt/(1+kt*dp/m.fc20)
        if not all(isfinite(v) for v in (stress,inst,alg,residual)) or abs(residual)>1e-14: raise ArithmeticError('nonfinite/inconsistent state')
        self._trial=ETCState(T,history,e,th,inst,stress,alg,dp,inc,residual,it)
        return self._trial
