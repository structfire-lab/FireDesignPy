"""R04 conservative elastic reference pencil and current tangent diagnostics."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class BucklingMode:
    load: float
    vector: tuple
    residual: float


def _reduced(matrix, free, scale):
    a=np.asarray(matrix,dtype=float); s=np.asarray(scale,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or s.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(s).all() or np.any(s<=0):
        raise ValueError('invalid matrix or scale')
    ids=tuple(free)
    if not ids or len(set(ids))!=len(ids) or any(type(i) is not int or not 0<=i<len(a) for i in ids): raise ValueError('invalid free DOFs')
    if np.max(abs(a-a.T))>1e-10*max(1.,np.max(abs(a))): raise ValueError('nonsymmetric matrix')
    return (a*s[:,None]*s[None,:])[np.ix_(ids,ids)],s,ids


def elastic_buckling(K,G,free,scale,*,count=3):
    """K-P G, G positive semidefinite per unit compression. No infinite modes returned."""
    if type(count) is not int or count<1: raise ValueError('positive mode count required')
    A,s,ids=_reduced(K,free,scale); B,_,_=_reduced(G,ids,scale)
    try: C=np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc: raise ValueError('reference stiffness not positive definite') from exc
    W=np.linalg.solve(C,B); W=np.linalg.solve(C,W.T).T; W=(W+W.T)/2
    vals,vecs=np.linalg.eigh(W); high=max(abs(vals))
    if high==0: return ()
    if vals[0]<-1e-11*high: raise ValueError('compression matrix not positive semidefinite')
    result=[]
    for i in range(len(vals)-1,-1,-1):
        if vals[i]<=1e-12*high or len(result)==count: break
        P=1/vals[i]; z=np.linalg.solve(C.T,vecs[:,i]); u=np.zeros(len(s)); u[list(ids)]=z*s[list(ids)]; u/=max(abs(u))
        r=A@z-P*B@z; er=np.linalg.norm(r)/(np.linalg.norm(A@z)+np.linalg.norm(P*B@z))
        result.append(BucklingMode(float(P),tuple(map(float,u)),float(er)))
    return tuple(result)


def tangent_stability(K,free,scale,*,tol=1e-10):
    """Inertia of symmetric conservative free tangent, not a failure criterion."""
    if not 0<tol<1: raise ValueError('invalid tolerance')
    A,_,_=_reduced(K,free,scale); eig=np.linalg.eigvalsh(A); band=tol*max(abs(eig))
    return dict(positive=int(np.sum(eig>band)),negative=int(np.sum(eig<-band)),near_zero=int(np.sum(abs(eig)<=band)),minimum=float(eig[0]),maximum=float(eig[-1]),band=float(band))
