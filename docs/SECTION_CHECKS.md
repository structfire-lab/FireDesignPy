# Checking a direct heat history and planar steel cuts

Use the current development sources and run `python -m examples.results.section_checks`.
The example contains two independent calculations. It does not transfer the coupon
temperatures to the beam.

For a linked calculation, run `python -m examples.results.heated_cantilever`.
The [heated cantilever](HEATED_CANTILEVER.md) uses a separate 20 °C start,
transfers the nodal field to steel fibers and checks the accepted reactions.

## Direct thermal history

Use `firethermalpy.section.history.solve_history` with a direct ThermalSolver, a
RobinRadiation boundary and uncompiled MaterialTable objects. Provide deterministic
boundary data. The solver uses copied geometry and tables. The record includes actual
film data digests at each internal time, the assembly choice, numerical limits, steel
tabulation options, material hashes, output temperatures and accepted step diagnostics.
Time zero contains initial values only. A failed solve returns no partial record.

Save `history.digest` separately. On a later read call
`verify_history(model, history, expected_digest=trusted_digest)`. This resamples
the boundary and checks the model and content against the trusted digest. It cannot
authenticate a changed record and a replacement digest supplied together. The interface
does not replace a restart checkpoint, compiled thermal kernel, cavity session or
exchange archive. A manually supplied table has a numerical fingerprint only.

Below 20 °C, the steel polynomial extension is an explicit research assumption for heat
transfer. Omitting the extension while supplying a lower limit retains the 20 °C
properties. Omitting the lower limit preserves the original range. See
[steel properties](provenance/firethermalpy/steel_ambient_extension.md) and
[conduction arithmetic](provenance/firethermalpy/relative_conduction.md).

## Cut forces from a current planar step

For a corotational PlanarTransfer with steel history sections and nodal loads, use
the following code immediately after a step has been accepted.

```python
from firedesign.model.structural_fire.planar_cuts import capture_steel_cuts

view = capture_steel_cuts(transfer, step)
for element in view.elements:
    print(element.element, element.resultants.at(0.5))
    for pair in element.stations:
        print(pair.section.s_m, pair.section.axial_N, pair.equilibrium.axial_N)
```

The readout uses the current state and the underlying steel station checks. It does
not advance history. The frame includes actions, generation, time and load factor.
Each station retains the original constitutive N and M. Compare these values with
the equilibrium field. Do not substitute the field for material stresses.

Use ratios from 0 at end i to 1 at end j. The chord length is current. Tension
and sagging are positive. V = dM/ds along the current chord. At a point load
inspect both adjacent ends separately. Do not average across a joint.

The numerical helper `project_gauss_resultants` accepts two to eight Gauss-Legendre
stations, ordered i to j. The caller owns ordering and units. From virtual work
with constant axial strain and linear bending strain, the equilibrium projection
is N = mean(Ng), M = mean(Mg) + 3 ξ mean(ξg Mg), where ξ = 2r − 1.
The normalized Gauss weights sum to one and mean(ξg²) = 1/3. Thus V is
6 mean(ξg Mg) divided by the current length. See the strain interpolation in
`firestructpy.thermoelastic.strain_matrix`. A member load between nodes would
require additional particular terms. Distributed or follower member loads and
arbitrary quadrature are outside this interface.
