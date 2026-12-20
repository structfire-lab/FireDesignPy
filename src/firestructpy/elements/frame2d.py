"""Element matrices from axial linear and transverse cubic Hermite fields."""
import numpy as np
from math import hypot
from ..model import real


def local_stiffness(section, length):
    L = real(length)
    if L <= 0:
        raise ValueError('zero or negative member length')
    # Axial energy: EA/(2L)*(u_j-u_i)^2.
    # Bending energy: EI/2 * integral (v'')^2 dx. Integrate two
    # linear curvature shape derivatives using exact 2-point Gauss rule.
    k = np.zeros((6,6))
    a = np.array([-1.,1.])
    k[np.ix_([0,3],[0,3])] = section.E*section.A/L*np.outer(a,a)
    kb = np.zeros((4,4))
    for xi in (0.5-0.5/np.sqrt(3.),0.5+0.5/np.sqrt(3.)):
        B = np.array([(12*xi-6)/L**2,(6*xi-4)/L,
                      (6-12*xi)/L**2,(6*xi-2)/L])
        kb += (section.E*section.I*L/2)*np.outer(B,B)
    k[np.ix_([1,2,4,5],[1,2,4,5])] = kb
    if not np.isfinite(k).all():
        raise ValueError('nonfinite element stiffness')
    return k


def member_matrices(first, second, section):
    dx,dy = second.x-first.x,second.y-first.y
    L = hypot(dx,dy)
    if not np.isfinite(L) or L <= 0:
        raise ValueError('invalid member geometry')
    c,s = dx/L,dy/L
    rot = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    T = np.zeros((6,6)); T[:3,:3]=rot; T[3:,3:]=rot
    kl = local_stiffness(section,L)
    return L,T,kl,T.T@kl@T


def uniform_equivalent_load(length, qx=0., qy=0.):
    """Consistent local nodal vector for constant line load N/m.

    Utility only: transform T.T @ f and add as nodal loads. The core
    model does not store distributed loads or fixed-end recovery terms.
    """
    L = real(length); qx,qy=real(qx),real(qy)
    if L <= 0:
        raise ValueError('invalid length')
    return np.array([qx*L/2,qy*L/2,qy*L**2/12,qx*L/2,qy*L/2,-qy*L**2/12])
