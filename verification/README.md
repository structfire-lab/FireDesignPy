# Verification and validation

Follow the [source installation](../README.md#installation) for FireDesignPy rc7 and StructDesignPy rc10. Include the section-history extra for the full suite.

### Selective heating and event diagnostics

Run `python -m examples.results.two_bay`. The two 2 m bays carry 10 and 8 kN at midspan. The left beam and shared column are heated. No exposure is applied to the right beam or the outside columns. Check 18 kN of total vertical reaction at each step. Compare midspan motion with the current chord, positive upwards. This short manufactured history does not establish a fire rating.

```python
from firedesign.response import Status, crossing, index, paired, scores

reference = index([(0, 0), (10, -1), (20, -3)])
model = index([(0, 0), (10, -2), (20, -4), (30, -5)])
times = paired(reference, [model])
assert scores("beam", "midspan", reference, model, times)["bias_mm"] == -1
event = crossing(reference, 2, completed=True)
assert event.status == Status.REACHED and event.time_s == 15
```

For a positive limit L (mm), the event is the first observation bracket containing a transition from above −L to at or below −L. Interpolate only within that interval. If the series begins at or below −L, ALREADY_AT_LIMIT gives an upper bound without an inferred event time. NOT_REACHED applies only to a completed series. INTERRUPTED denotes an incomplete series without an observed crossing. A later stop does not erase an observed crossing. Use the solver's actual completion flag. Invalid values, including nonfinite limits, raise ValueError. Use index before constructing a mapping to catch duplicate times.

The free-section check compares the strain and curvature from zero axial force and moment with an independent stiffness-weighted calculation. Two fields can preserve both temperature moments while changing local stresses. See [the test](response/test_projection.py).

### Existing checks

The storage tests cover zero increments at knots, heating and cooling across
a knot, and a common shift of the enthalpy reference. For a linear segment
with slope c, the energy increment per unit length is A c ΔT. Adding a
constant to the enthalpy table must leave that increment unchanged.

```console
python -m pytest -q verification
python -m examples.results.section_checks
python -m examples.results.heated_cantilever
```

The full suite uses pytest to include both unittest cases and parameterized checks. See [section checks](../docs/SECTION_CHECKS.md) for the two independent synthetic examples.

## Prescribed temperatures

Run `python -m examples.results.thermal_restraint` and see the
[worked verification](../docs/paths.html) for a restrained material point,
a fixed beam and two loading orders in a single-bay frame. The beam test
uses a discrete vertical equilibrium equation. The load-order comparison
uses regression targets for this particular mesh and steel law.

## Checks in this repository

The [cantilever check](../docs/HEATED_CANTILEVER.md) pairs each thermal cell
with a material point at each station by ID, tests the ambient tip displacement
and verifies the reaction moment on the deformed chord. It also exercises
rejected histories and stale or foreign accepted states.

| Check | Independent expectation or comparison |
| --- | --- |
| Material properties | At 600 °C the 355 MPa steel input gives 166.85 MPa and the 30 MPa concrete input gives 13.5 MPa. Steel conductivity is 34.02 W/(m K). See the [edition references](../README.md#material-models-and-references). |
| Review | Reject missing exposure, incorrect units, reflected axes, a changed thickness, altered table bytes and execution keys. |
| Thermal history | Compare every pair of face temperatures by symmetry. At 300 s compare the faces and corner with the earlier synthetic run, rounded to six decimal places. This is a regression check. |
| Temperature transfer | The positive quarter has 210 steel triangles. Their total area is (0.240² − 0.224²) / 4 = 0.001856 m². The mean of a linear field on each triangle equals the average of its three nodal values. The coating is excluded. |
| Result integrity | Verify a completed review, then reject an incorrect digest, an overwritten file and a request to reuse an existing output directory. |

The 61 samples include the initial state. The matching triangle test covers coincident source and target geometry. It does not establish accuracy on unrelated meshes. The example has no time-dependent structural loads or fire resistance rating.

## Heated beam

The [beam example](../examples/beam/model.py) uses 25 snapshots. The 20 °C
FDPy and SDPy midspan displacements agree with −PL³/(48EI). Uniform heating
and both signs of a linear gradient check the sign of expansion and bending.
For the transient field, [the tests](test_beam.py) integrate temperature
and its first moment directly from triangle nodes. This bypasses the
structural fiber mapping. It checks the transfer and mechanical response
using the same thermal field. The transient heat solution still requires
independent spatial and time refinement before quantitative application.

## Experimental validation

**NOT_ASSIGNED.** The verification examples use synthetic inputs. Experimental comparisons require a specimen identifier, measurement location, units, time origin, treatment of missing samples, model version and a documented right to redistribute the data. Keep numerical comparisons and laboratory observations in separate series. No experimental acceptance threshold is defined here.

[Offline guide](../docs/index.html) · [Example input](../examples/protected_tube/draft.json) · [AI drafting exercise](../examples/protected_tube/PROMPT.md)

## Bilingual documentation

Run `python -I verification/check_languages.py` from the repository root.
The check compares English and Korean anchors, examples, equations, symbol
labels, numeric table cells, and reference links. It also follows local links
and fragments. A reviewer still needs to check translated explanations and
the meaning of units and sign conventions.
