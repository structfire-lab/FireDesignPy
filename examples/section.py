import numpy as np
from firethermalpy import MaterialTable, RobinRadiation, ThermalMesh, ThermalSolver

mesh = ThermalMesh([[0, 0], [0.01, 0], [0, 0.01]],
                   [[0, 1, 2]], [0], [[0, 1]])
material = MaterialTable([0, 1200], [45, 45], [3925000, 3925000])
bc = RobinRadiation(100., 100., 25., 0.)
solver = ThermalSolver(mesh, {0: material}, bc)
T, info = solver.advance(np.full(3, 20.), 1., 1.)
assert 20 < T.mean() < 100
print(f"Mean = {T.mean():.6f} C")
