"""Stress-free polygonal pin-ended columns and conservative eccentric loads (SI)."""
from math import sin, pi
from ..model import Node, Restraint, real
from .nonlinear import NonlinearMember
from .corotational import CorotationalStructure


def pin_column(length, elements, section, *, amplitude=0., order=3):
    """Initial sine ordinates are reference coordinates, not applied displacements."""
    L,e=real(length),real(amplitude)
    if L<=0 or type(elements) is not int or elements<2 or abs(e)>L/100:
        raise ValueError('positive length, at least two elements, |amplitude| <= L/100')
    nodes=tuple(Node(L*i/elements,0. if i in (0,elements) else e*sin(pi*i/elements)) for i in range(elements+1))
    members=tuple(NonlinearMember(str(i),i,i+1,section,order) for i in range(elements))
    return nodes,CorotationalStructure(nodes,members,[Restraint(0,0),Restraint(0,1),Restraint(elements,1)])


def compression_load(elements, P, *, eccentricity=0.):
    """Dead horizontal compression and fixed end couples +Pe,-Pe; positive bows +y.
    Not an offset rigid arm, follower load or a load that rotates with the member.
    """
    P,e=real(P),real(eccentricity)
    if type(elements) is not int or elements<2 or P<0: raise ValueError('invalid compression load')
    f=[0.]*(3*(elements+1)); f[-3]=-P; f[2]=P*e; f[-1]=-P*e
    return tuple(f)


def total_ordinates(nodes,state):
    if len(state.displacement)!=3*len(nodes): raise ValueError('node/state mismatch')
    return tuple(n.y+state.displacement[3*i+1] for i,n in enumerate(nodes))
