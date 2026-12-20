"""FS02 R02 experimental 2D thermoelastic frame; constant section along each member."""
from dataclasses import dataclass
from math import hypot, sqrt
import numpy as np
from ..model import Node, Restraint, NodalLoad, index, node_dofs
from ..sections import FiberSection
from ..solve import MechanismError

@dataclass(frozen=True)
class ThermalMember:
    start: int
    end: int
    section: FiberSection

    def __post_init__(self):
        for key in ('start','end'):
            object.__setattr__(self,key,index(getattr(self,key)))
        if self.start==self.end or not isinstance(self.section,FiberSection):
            raise ValueError('distinct nodes and a constant FiberSection required')

@dataclass(frozen=True)
class ThermalModel:
    nodes: tuple[Node,...]
    members: tuple[ThermalMember,...]
    restraints: tuple[Restraint,...]=()
    loads: tuple[NodalLoad,...]=()

    def __post_init__(self):
        for key,cls in (('nodes',Node),('members',ThermalMember),('restraints',Restraint),('loads',NodalLoad)):
            seq=tuple(getattr(self,key))
            if not all(isinstance(x,cls) for x in seq): raise ValueError('invalid '+key)
            object.__setattr__(self,key,seq)
        if not self.nodes or not self.members: raise ValueError('empty model')
        n=len(self.nodes)
        if any(max(m.start,m.end)>=n for m in self.members) or any(r.node>=n for r in (*self.restraints,*self.loads)):
            raise ValueError('node index out of range')
        if len(set(self.restraints))!=len(self.restraints): raise ValueError('duplicate restraint')

GAUSS=(.5-.5/sqrt(3),.5+.5/sqrt(3))

def strain_matrix(L,xi):
    return np.array([[-1/L,0,0,1/L,0,0],
                     [0,(12*xi-6)/L**2,(6*xi-4)/L,0,(6-12*xi)/L**2,(6*xi-2)/L]])

def element(first,second,section):
    """L, global-to-local T, local K and positive equivalent thermal load."""
    if not isinstance(section,FiberSection): raise ValueError('constant FiberSection required')
    dx,dy=second.x-first.x,second.y-first.y; L=hypot(dx,dy)
    if not np.isfinite(L) or L<=0: raise ValueError('invalid member length')
    c,s=dx/L,dy/L; rot=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    T=np.zeros((6,6)); T[:3,:3]=rot; T[3:,3:]=rot
    D,p,_=section.integrals(); K=np.zeros((6,6)); f=np.zeros(6)
    for xi in GAUSS:
        B=strain_matrix(L,xi); K+=(L/2)*(B.T@D@B); f+=(L/2)*(B.T@p)
    if not np.isfinite(K).all() or not np.isfinite(f).all(): raise ArithmeticError('nonfinite element')
    return L,T,K,f

@dataclass(frozen=True)
class ThermalResult:
    displacement: np.ndarray
    reaction: np.ndarray
    K_global: np.ndarray
    external_load: np.ndarray
    thermal_load: np.ndarray
    local_end_forces: np.ndarray
    local_thermal_loads: np.ndarray
    gauss_strain: np.ndarray
    gauss_force: np.ndarray
    gauss_stress: tuple[np.ndarray,...]
    member_energy: np.ndarray
    strain_energy: float
    free_dofs: tuple[int,...]
    scaled_condition: float

def assemble(model):
    n=3*len(model.nodes); K=np.zeros((n,n)); F=np.zeros(n); H=np.zeros(n); data=[]
    for m in model.members:
        ids=list(node_dofs(m.start)+node_dofs(m.end))
        L,T,k,h=element(model.nodes[m.start],model.nodes[m.end],m.section)
        K[np.ix_(ids,ids)]+=T.T@k@T; H[ids]+=T.T@h
        data.append((ids,L,T,k,h,m.section))
    for p in model.loads: F[list(node_dofs(p.node))]+=(p.fx,p.fy,p.mz)
    if not all(np.isfinite(a).all() for a in (K,F,H)): raise ArithmeticError('nonfinite assembly')
    return K,F,H,data

def solve_thermal(model):
    if not isinstance(model,ThermalModel): raise ValueError('ThermalModel required')
    K,F,H,data=assemble(model); fixed={3*r.node+r.dof for r in model.restraints}
    free=tuple(i for i in range(len(F)) if i not in fixed); u=np.zeros_like(F); condition=1.
    if free:
        ids=list(free); k=K[np.ix_(ids,ids)]; diag=np.diag(k)
        if np.any(diag<=0): raise MechanismError('nonpositive reduced diagonal')
        scale=1/np.sqrt(diag); ks=scale[:,None]*k*scale[None,:]; eig=np.linalg.eigvalsh((ks+ks.T)/2)
        if eig[0]<=1e-12*eig[-1]: raise MechanismError('mechanism or numerically unresolved stiffness')
        condition=float(eig[-1]/eig[0])
        try: u[ids]=scale*np.linalg.solve(ks,scale*(F+H)[ids])
        except np.linalg.LinAlgError as exc: raise MechanismError('linear solve failed') from exc
    R=K@u-H-F; q=[]; hs=[]; es=[]; ss=[]; stresses=[]; energies=[]
    for ids,L,T,k,h,section in data:
        dl=T@u[ids]; q.append(k@dl-h); hs.append(h); rr=[]
        for xi in GAUSS: rr.append(section.response(*(strain_matrix(L,xi)@dl)))
        es.append([r.strain for r in rr]); ss.append([r.force for r in rr]); stresses.append(np.array([r.stress for r in rr])); energies.append(L/2*sum(r.energy_per_length for r in rr))
    if not all(np.isfinite(x).all() for x in (u,R,q,hs,es,ss,energies)): raise ArithmeticError('nonfinite response')
    U=float(sum(energies))
    if not np.isfinite(U): raise ArithmeticError('nonfinite total energy')
    return ThermalResult(u.reshape(-1,3),R.reshape(-1,3),K,F.reshape(-1,3),H.reshape(-1,3),np.array(q),np.array(hs),np.array(es),np.array(ss),tuple(stresses),np.array(energies),U,free,condition)
