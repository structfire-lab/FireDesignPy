"""R03 structural adapter; preserve R02 Newton/transaction contract."""
import numpy as np
from .nonlinear import NonlinearStructure
from ..elements.corotational2d import CorotationalFrame2D

class CorotationalStructure(NonlinearStructure):
    def __init__(self,nodes,members,restraints):
        nodes,members=tuple(nodes),tuple(members)
        super().__init__(nodes,members,restraints)
        self._elements=tuple(CorotationalFrame2D(nodes[m.start],nodes[m.end],m.section,order=m.order) for m in members)
        z=np.zeros(self._size)
        self._committed=self._assemble(z,z,tuple(q.committed for q in self._elements),True)
