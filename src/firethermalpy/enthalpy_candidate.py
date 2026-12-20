"""Research candidate: nodal lumped enthalpy, exact TRI3-edge radiation quadrature.
Independent of structural engines. SI; temperature in Celsius; flux positive inward.
Legacy tri3.ThermalSolver is unchanged. No production/IP approval.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .section import ThermalSolver, RobinRadiation, MaterialTable, StepFailure


def enthalpy_table(temperature_C, conductivity, volumetric_capacity, latent=()):
    """Piecewise-linear enthalpy; latent entries (start_C,end_C,J/m3).
    Sensible energy integrates linear capacity exactly at supplied knots.
    Each latent interval endpoint must be a knot; no irreversible drying model.
    """
    t=np.asarray(temperature_C,float); c=np.asarray(volumetric_capacity,float)
    base=MaterialTable(t,conductivity,c)
    H=base.enthalpy.copy()
    for a,b,q in latent:
        if not np.isfinite([a,b,q]).all() or not a<b or q<0 or a not in t or b not in t:
            raise ValueError('invalid latent interval; endpoints must be knots')
        H+=q*np.clip((t-a)/(b-a),0,1)
    return MaterialTable(t,conductivity,c,H)


@dataclass
class MixedBoundary:
    robin: RobinRadiation = field(default_factory=lambda: RobinRadiation(20,20,0,0))
    inward_flux_W_m2: object = 0.
    prescribed_C: dict = field(default_factory=dict)

    def flux(self,n,t):
        v=self.inward_flux_W_m2
        a=np.broadcast_to(np.asarray(v(t) if callable(v) else v,float),(n,)).copy()
        if not np.isfinite(a).all(): raise ValueError('nonfinite flux')
        return a


class EnthalpySolver(ThermalSolver):
    """Separate candidate; linear H interpolation and one-sided knot tangent.
    Conductivity at element mean; nodal lumped storage; three-point Gauss edge.
    Dirichlet residual is inward reaction (W/m); include it in energy closure.
    """
    def __init__(self,mesh,materials,boundary,limits_C=None):
        super().__init__(mesh,materials,boundary.robin,limits_C)
        self.mixed=boundary
        self.fixed=np.array(sorted(boundary.prescribed_C),dtype=np.int64)
        if any(not isinstance(i,(int,np.integer)) or i<0 or i>=mesh.n for i in boundary.prescribed_C):
            raise ValueError('invalid prescribed node')
        self.free=np.setdiff1d(np.arange(mesh.n),self.fixed)
        x,w=np.polynomial.legendre.leggauss(3)
        self.N=np.column_stack(((1-x)/2,(1+x)/2)); self.w=w/2

    def fixed_values(self,t):
        a=np.array([v(t) if callable(v) else v for v in (self.mixed.prescribed_C[i] for i in self.fixed)],float)
        if a.shape!=self.fixed.shape or not np.isfinite(a).all() or np.any(a<self.lo) or np.any(a>self.hi):
            raise ValueError('invalid prescribed temperature')
        return a

    def residual(self,old,new,dt,end,jac=False):
        m=self.mesh; old=np.asarray(old,float); new=np.asarray(new,float)
        if old.shape!=(m.n,) or new.shape!=(m.n,) or not np.isfinite(old).all() or not np.isfinite(new).all() or min(old.min(),new.min())<self.lo or max(old.max(),new.max())>self.hi or not np.isfinite([dt,end]).all() or dt<=0:
            raise ValueError('invalid thermal state')
        g,r,h,e=self.boundary.arrays(len(m.bn),end); q=self.mixed.flux(len(m.bn),end)
        ge=new[m.c]; go=old[m.c]; k,_,_,dk,_=self._props(ge.mean(1))
        _,_,H,_,dH=self._props(ge); Ho=self._props(go)[2]
        sc=m.area/3/dt; kg=np.einsum('eij,ej->ei',m.ke,ge)
        re=sc[:,None]*(H-Ho)+k[:,None]*kg
        te=new[m.bn]@self.N.T; TK=te+273.15; TR=r[:,None]+273.15
        rad=e[:,None]*5.67e-8
        flux=h[:,None]*(te-g[:,None])+rad*(TK**4-TR**4)-q[:,None]
        rb=m.L[:,None]*((flux*self.w)@self.N)
        R=np.bincount(m.c.ravel(),weights=re.ravel(),minlength=m.n)+np.bincount(m.bn.ravel(),weights=rb.ravel(),minlength=m.n)
        storage=float(np.sum(sc[:,None]*(H-Ho))*dt)
        boundary=float(-dt*np.sum(rb)); reaction=float(dt*np.sum(R[self.fixed])); heat=boundary+reaction
        info=dict(storage_J_m=storage,boundary_heat_J_m=boundary,dirichlet_heat_J_m=reaction,heat_J_m=heat,energy_relative=abs(storage-heat)/max(abs(storage),abs(boundary)+abs(reaction),1.),residual_inf_W_m=float(np.max(abs(R[self.free]),initial=0.)),fixed_residual_W_m=R[self.fixed].tolist())
        if not jac:return R,info
        je=k[:,None,None]*m.ke+np.eye(3)[None,:,:]*(sc[:,None]*dH)[:,None,:]+(kg*dk[:,None])[:,:,None]/3
        tangent=h[:,None]+4*rad*TK**3
        jb=m.L[:,None,None]*np.einsum('eg,g,gi,gj->eij',tangent,self.w,self.N,self.N)
        J=coo_matrix((je.ravel(),(m.er,m.ec)),shape=(m.n,m.n)).tocsr()+coo_matrix((jb.ravel(),(m.br,m.bc)),shape=(m.n,m.n)).tocsr()
        return R,J,info

    def advance(self,old,dt,end):
        u=np.array(old,float,copy=True); u[self.fixed]=self.fixed_values(end); f=self.free
        for i in range(60):
            R,J,info=self.residual(old,u,dt,end,True)
            if info['residual_inf_W_m']<=1e-7 and info['energy_relative']<=1e-7:
                return u,dict(iterations=i,**info)
            d=spsolve(J[f][:,f],-R[f])
            if not np.isfinite(d).all():raise StepFailure('nonfinite direction')
            merit=np.linalg.norm(R[f])
            for j in range(24):
                a=2.**(-j); v=u.copy(); v[f]+=a*d
                if v.min()<self.lo or v.max()>self.hi:continue
                if np.linalg.norm(self.residual(old,v,dt,end)[0][f])<merit*(1-1e-4*a):u=v;break
            else:raise StepFailure('candidate line search exhausted')
        raise StepFailure('candidate Newton iteration limit')

    def solve(self,initial_C,times_s,max_dt_s):
        u=np.broadcast_to(np.asarray(initial_C,float),(self.mesh.n,))
        if not np.allclose(u[self.fixed],self.fixed_values(0),rtol=0,atol=1e-10):
            raise ValueError('initial temperature violates prescribed boundary')
        return super().solve(initial_C,times_s,max_dt_s)
