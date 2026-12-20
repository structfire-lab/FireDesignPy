"""R06 isothermal ascending ETC cycle; explicit research reloading rule."""
from dataclasses import dataclass
from math import isfinite
from .concrete import ConcreteEnvelope, number, temperature
from .etc_state import ETCPoint, CreepHistory

@dataclass(frozen=True)
class CycleState:
    T: float
    history: CreepHistory
    total_strain: float
    instantaneous_strain: float
    stress: float
    tangent: float
    anchor_strain: float
    anchor_stress: float
    plastic_strain: float
    branch: str

class IsothermalETCCycle:
    """Copy a committed R05 point; fixed T only, no transfer back to heating."""
    def __init__(self, point):
        if not isinstance(point, ETCPoint) or point.pending is not None:
            raise ValueError('committed R05 point without pending trial required')
        c=point.committed
        self._material=ConcreteEnvelope(point.fc20,'ETC_EXACT')
        self._thermal=c.thermal_strain
        # FS03 R06A choice for isothermal unloading and reloading. The irreversible
        # strain split follows Gernay and Franssen (2012), Sections 2.3 and 4.3.
        # The initial-tangent unloading rule is specific to this implementation.
        self._E=self._material.evaluate(0.,c.T).tangent
        z=c.instantaneous_strain
        # Only compressive envelope or stress-free initialization; tension gap not transferred.
        if z>0 or c.T!=c.history.Tmax or self._E<=0:
            raise ValueError('compressive ascending anchor required')
        r=self._material.evaluate(z,c.T)
        if abs(r.stress-c.stress)>1e-12*point.fc20:
            raise ValueError('source not on envelope')
        self._committed=CycleState(c.T,c.history,c.total_strain,z,r.stress,r.tangent,z,r.stress,z-r.stress/self._E,'envelope')
        self._trial=None
    @property
    def committed(self): return self._committed
    @property
    def pending(self): return self._trial
    @property
    def unloading_modulus(self): return self._E
    def rollback(self):
        self._trial=None
        return self._committed
    def commit(self):
        if self._trial is None: raise RuntimeError('no valid trial')
        self._committed=self._trial
        self._trial=None
        return self._committed
    def trial(self,total_strain,T):
        self._trial=None
        c=self._committed; e=number(total_strain); T=temperature(T,20,800)
        if T!=c.T: raise ValueError('temperature evolution not qualified for cycle')
        z=e-self._thermal-c.history.creep
        za,sa,p=c.anchor_strain,c.anchor_stress,c.plastic_strain
        if z<=za:
            r=self._material.evaluate(z,T); s,k=r.stress,r.tangent
            za,sa=z,s; p=z-s/self._E; branch='envelope'
        elif z<=p:
            s=min(0.,self._E*(z-p)); k=self._E; branch='linear_cycle'
        else:
            s=k=0.; branch='open'
        if not all(isfinite(v) for v in (z,s,k,za,sa,p)):
            raise ArithmeticError('nonfinite cycle')
        self._trial=CycleState(T,c.history,e,z,s,k,za,sa,p,branch)
        return self._trial
