import pytest
from firethermalpy import ThermalMesh, ThermalSolver, RobinRadiation, MaterialTable
from firestructpy import Node,ElasticSection,FrameMember,Restraint,NodalLoad,Model,solve
import numpy as np

def test_unsupported_boundary():
    mesh=ThermalMesh([[0,0],[.01,0],[0,.01]],[[0,1,2]],[0],[[0,1]])
    material=MaterialTable([0.,1200.],[45.,45.],[3925000.]*2)
    with pytest.raises(ValueError,match="RobinRadiation"):
        ThermalSolver(mesh,{0:material},object())
    solver=ThermalSolver(mesh,{0:material},RobinRadiation(20.,20.,25.,.7))
    old=np.full(3,20.)
    new,_=solver.advance(old,1.,1.)
    np.testing.assert_allclose(new,old,rtol=0,atol=1e-12)
    solver.boundary=object()
    with pytest.raises(ValueError,match="RobinRadiation"):
        solver.advance(old,1.,2.)

def test_cantilever():
    section=ElasticSection(200e9,.01,8e-5)
    m=Model((Node(0,0),Node(2,0)),(FrameMember(0,1,section),),
            tuple(Restraint(0,k) for k in range(3)),(NodalLoad(1,fy=-3000),))
    result=solve(m)
    assert result.displacement[1,1] == pytest.approx(-.0005)
