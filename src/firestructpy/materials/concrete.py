"""R04 concrete point envelopes; compression negative, SI, no material history."""
from dataclasses import dataclass
from bisect import bisect_right
from math import isfinite, ulp
from numbers import Real

# BS EN 1994-1-2:2026, Table 5.5 and Figure 5.7. Siliceous concrete.
# Stop at 1100 C. The 1200 C row supplies no strain pair.
# Compression magnitudes in the tables become negative stress in evaluate().
_T=(20,100,200,300,400,500,600,700,800,900,1000,1100)
_K=(1,1,.95,.85,.75,.60,.45,.30,.15,.08,.04,.01)
_P=(.0025,.004,.0055,.007,.010,.015,.025,.025,.025,.025,.025,.025)
_U=(.020,.0225,.025,.0275,.030,.0325,.035,.0375,.040,.0425,.045,.0475)
# Gernay and Franssen (2012), Table 1. Minimum peak strains for the ETC split.
# The local ETC domain ends at 800 C. DOI 10.1016/j.firesaf.2012.02.001.
_M=(.0025,.0025,.003,.004,.0045,.0055,.0065,.0075,.0085)
_MODES=('EC4','ETC_EXACT','ETC_N2')


def number(x):
    if isinstance(x,bool) or not isinstance(x,Real): raise ValueError('finite real required')
    try: v=float(x)
    except (ValueError,OverflowError) as exc: raise ValueError('finite real required') from exc
    if not isfinite(v): raise ValueError('finite real required')
    return v


def temperature(T,lo,hi):
    T=number(T)
    if not lo<=T<=hi: raise ValueError('temperature outside qualified domain')
    return T


def blend(T,values):
    ts=_T[:len(values)]; i=min(bisect_right(ts,T)-1,len(ts)-2)
    return ((ts[i+1]-T)*values[i]+(T-ts[i])*values[i+1])/(ts[i+1]-ts[i])


# BS EN 1994-1-2:2026, (5.29)-(5.30), siliceous aggregate. The relative strain
# helper separately subtracts the value at the specified reference temperature.
def thermal_strain_raw(T):
    T=temperature(T,20,1200)
    return -1.8e-4+9e-6*T+2.3e-11*T**3 if T<=700 else .014


def thermal_strain_relative(T,Tref=20.):
    """Explicit stress-free reference; never subtracted by evaluate()."""
    return thermal_strain_raw(T)-thermal_strain_raw(Tref)


@dataclass(frozen=True)
class ConcreteProperties:
    fc: float
    peak: float
    end: float | None
    implicit_peak: float
    phi: float | None
    minimum_peak: float | None


@dataclass(frozen=True)
class ConcreteResponse:
    stress: float
    tangent: float | None
    branch: str
    iterations: int=0
    inverse_residual: float=0.


@dataclass(frozen=True)
class ConcreteEnvelope:
    fc20: float
    mode: str='EC4'

    def __post_init__(self):
        f=number(self.fc20)
        if f<=0 or self.mode not in _MODES: raise ValueError('invalid strength or mode')
        object.__setattr__(self,'fc20',f)

    def properties(self,T):
        T=temperature(T,100 if self.mode=='ETC_N2' else 20,1100 if self.mode=='EC4' else 800)
        k,p,u=(blend(T,v) for v in (_K,_P,_U)); fc=self.fc20*k
        if fc<=0 or not isfinite(fc/p): raise ValueError('unresolved strength or stiffness')
        if self.mode=='EC4': return ConcreteProperties(fc,p,u,p,None,None)
        m=blend(T,_M); ph=(2./3)*(p-m)/k
        return ConcreteProperties(fc,(p+2*m)/3,None,p,ph,m)

    def evaluate(self,epsilon_mech,T):
        """ETC input is instantaneous strain; EC4 input includes implicit creep.
        No thermal strain subtraction, history evolution or cooling law here.
        """
        e=number(epsilon_mech); p=self.properties(T); x=-e
        if e>0: return ConcreteResponse(0.,0.,'no_tension')
        if self.mode=='EC4':
            if x>p.end+8*ulp(p.end): raise ValueError('beyond EC4 endpoint')
            if abs(x-p.end)<=8*ulp(p.end): return ConcreteResponse(0.,None,'ultimate_endpoint')
            if x>p.peak+8*ulp(p.peak): return ConcreteResponse(-p.fc*(p.end-x)/(p.end-p.peak),-p.fc/(p.end-p.peak),'descending')
        elif x>p.peak+8*ulp(p.peak): raise ValueError('ETC postpeak not qualified')
        if abs(x-p.peak)<=8*ulp(p.peak): return ConcreteResponse(-p.fc,0.,'peak')
        # Gernay and Franssen (2012), 4.5, Eq. (14) with n=2. Local tangent
        # by differentiation. This approximation is restricted to 100-800 C here.
        if self.mode=='ETC_N2':
            r=x/p.peak; den=1+r*r
            return ConcreteResponse(-p.fc*2*r/den,2*p.fc/p.peak*(1-r*r)/den**2,'ascending')
        if self.mode=='EC4' or p.phi==0:
            r=x/p.implicit_peak; iterations=0; residual=0.
        else:
            # Gernay and Franssen (2012), Eq. (11). Eliminate stress and solve the
            # ascending branch by bisection with the existing inverse residual check.
            # Monotone dimensionless inverse: z/p = r*(2*m/p+r^3)/(2+r^3).
            target=x/p.implicit_peak; mu=p.minimum_peak/p.implicit_peak
            lo,hi=target,min(1.,target/mu); iterations=0
            if x==0: r=0.
            else:
                for iterations in range(1,61):
                    r=(lo+hi)/2; r3=r**3; value=r*(2*mu+r3)/(2+r3)
                    if value<target: lo=r
                    else: hi=r
                    if hi-lo<=4*ulp(hi): break
                r=(lo+hi)/2
            residual=abs(r*(2*mu+r**3)/(2+r**3)-target)
            if residual>max(2e-14*target,4*ulp(target)): raise ArithmeticError('ETC inverse did not converge')
        # BS EN 1994-1-2:2026, Figure 5.7, range I. The ETC tangent below also
        # differentiates the implicit strain transformation in Eq. (11).
        den=2+r**3; s=p.fc*3*r/den; kt=6*p.fc/p.implicit_peak*(1-r**3)/den**2
        if self.mode=='ETC_EXACT': kt=kt/(1-p.phi*kt/self.fc20)
        if not isfinite(s) or not isfinite(kt): raise ArithmeticError('nonfinite response')
        return ConcreteResponse(-s,kt,'ascending',iterations,residual)


def cooling_properties(T,Tmax):
    """Legacy scalar reference outside ETC and evaluate().

    Compare BS EN 1994-1-2:2026, (5.34)-(5.37). The intermediate branch
    here retains its earlier interpolation instead of the (5.36) multiplier.
    """
    Tmax=temperature(Tmax,20,1100); T=temperature(T,20,Tmax)
    k,p,u=(blend(Tmax,v) for v in (_K,_P,_U))
    residual=k if Tmax<100 else .95-.185*(Tmax-100)/200 if Tmax<300 else .9*k
    kc=k if Tmax==20 else residual+(k-residual)*(T-20)/(Tmax-20)
    return kc,p,-k/(u-p),p+kc*(u-p)/k
