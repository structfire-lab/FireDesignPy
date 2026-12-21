# Pairwise temperature differences in TRI3 conduction

For direct section solves, `ThermalSolver(mesh, materials, boundary, relative_conduction=True)`
enables an alternative floating-point evaluation. The default and the facet factory
retain the original matrix product. Record this option when comparing runs.

Start from the weak form of Fourier conduction for unit out-of-plane length.
For linear basis functions the geometry operator is
`G[i,j] = area * grad(N_i) dot grad(N_j)` (see `section/elements/tri3.py`).
Since the shape functions sum to one, the gradients sum to zero. Consequently
`r_i = k(Tmean) * sum_{j != i} G[i,j] * (T_j - T_i)` in W/m.
Opposite endpoints receive opposite terms. A spatially constant field gives
exactly zero conduction before the storage and boundary terms are added.

Differentiate the same sum. The diagonal geometry entry is the negative sum
of the other entries of its row. The temperature derivative of conductivity
also contributes `k'(Tmean) * (G T)_i / 3` in each column. The secant storage
term and its derivative are unchanged. Conductivity is in W/(m K) and nodal
temperature differences in K.

This is an algebraic rearrangement. It does not guarantee monotonicity for
obtuse triangles, change quadrature or alter the bounds on trial temperatures.
