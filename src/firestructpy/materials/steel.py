"""EC3 2024/2005 isothermal monotonic steel envelope. SI, Celsius, no history."""
from dataclasses import dataclass
from bisect import bisect_right
from math import isfinite, sqrt, hypot, ulp
from numbers import Real

# EN 1993-1-2:2005, 3.2.1, Table 3.1. Factors multiply fy20, fy20 and E20.
# The branch below interpolates between tabulated temperatures in degrees Celsius.
_T = (20,100,200,300,400,500,600,700,800,900,1000,1100,1200)
_Y = (1,1,1,1,1,.78,.47,.23,.11,.06,.04,.02,0)
_P = (1,1,.807,.613,.42,.36,.18,.075,.05,.0375,.025,.0125,0)
_E = (1,1,.9,.8,.7,.6,.31,.13,.09,.0675,.045,.0225,0)


def _number(x):
    if isinstance(x,bool) or not isinstance(x,Real): raise ValueError('finite real required')
    try: v=float(x)
    except (ValueError,OverflowError) as exc: raise ValueError('finite real required') from exc
    if not isfinite(v): raise ValueError('finite real required')
    return v


def _temperature(T):
    T=_number(T)
    if not 20<=T<=1200: raise ValueError('temperature outside 20..1200 C')
    return T


def _blend(T,values):
    i=min(bisect_right(_T,T)-1,len(_T)-2)
    # Weighted distances avoid loss of the small positive factor near 1200 C.
    return (( _T[i+1]-T)*values[i]+(T-_T[i])*values[i+1])/(_T[i+1]-_T[i])


def reduction_factors(T):
    """Return ky, kp, kE (separate linear interpolation)."""
    T=_temperature(T)
    return tuple(_blend(T,v) for v in (_Y,_P,_E))


# BS EN 1993-1-2:2024, 5.3.1.2, Eqs. (5.7)-(5.9). Free axial strain.
# The first branch is factored about 20 C. At 750 C this code takes the plateau.
def thermal_strain(T):
    """Free thermal strain relative to 20 C, not an incremental coefficient."""
    T=_temperature(T)
    if T<750: return (T-20)*(1.2e-5+4e-9*(T+20))
    if T<=860: return .011
    return .011+2e-5*(T-860)


@dataclass(frozen=True)
class SteelProperties:
    fy: float
    fp: float
    E: float
    ep: float | None
    gap: float


@dataclass(frozen=True)
class SteelResponse:
    stress: float
    tangent: float | None
    branch: str
    thermal_strain: float


@dataclass(frozen=True)
class SteelEnvelope:
    fy20: float
    E20: float=210e9

    def __post_init__(self):
        for name in ('fy20','E20'):
            v=_number(getattr(self,name))
            if v<=0: raise ValueError('positive material properties required')
            object.__setattr__(self,name,v)

    def properties(self,T):
        T=_temperature(T); ky,kp,ke=reduction_factors(T)
        y,p,E=self.fy20*ky,self.fy20*kp,self.E20*ke
        # Interpolate the strength gap directly to avoid cancellation near 100 C.
        gap=self.fy20*_blend(T,tuple(a-b for a,b in zip(_Y,_P)))
        if T==1200: return SteelProperties(0.,0.,0.,None,0.)
        if min(y,p,E)<=0 or not all(isfinite(v) for v in (y,p,E,gap)): raise ValueError('unresolved material properties')
        ep=p/E; d=.02-ep
        if not 0<=ep<.02 or (gap>0 and not 2*gap<d*E): raise ValueError('incompatible ellipse parameters')
        return SteelProperties(y,p,E,ep,gap)

    def evaluate(self,epsilon_mech,T):
        """Input is mechanical strain: never subtract thermal strain here."""
        e=_number(epsilon_mech); x=abs(e); T=_temperature(T); p=self.properties(T); th=thermal_strain(T)
        if x>.20: raise ValueError('strain outside envelope domain')
        if x==.20: return SteelResponse(0.,None,'ultimate_endpoint',th)
        if T==1200: return SteelResponse(0.,0.,'zero_stiffness',th)
        sign=-1. if e<0 else 1.
        # Float encodings of the exact proportional limit can differ by a few ulps.
        # The R01 exact-point convention is elastic within this narrow band.
        if x<=p.ep+4*ulp(p.ep):
            s,k,b=p.E*min(x,p.ep),p.E,'elastic'
        # EN 1993-1-2:2005, Fig. 3.1. Normalized elliptical transition from the
        # proportional limit to yield. Gap scaling and the tangent are local derivations.
        elif x<.02 and p.gap>0:
            d=.02-p.ep; t=(x-p.ep)/d; q=p.gap/(p.E*d)
            r=q/sqrt(1-2*q); z=t*(2-t); w=hypot(r,sqrt(z))
            # Rationalized increment; derivative uses the same algebraic ellipse.
            s=p.fp+p.E*d*r*z/(w+r); k=p.E*r*(1-t)/w; b='transition'
        elif x<=.15: s,k,b=p.fy,0.,'plateau'
        else: s,k,b=p.fy*(.20-x)/.05,-p.fy/.05,'descending'
        if not isfinite(s) or not isfinite(k): raise ArithmeticError('nonfinite response')
        return SteelResponse(sign*s,k,b,th)
