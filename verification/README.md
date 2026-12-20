# Verification and validation

From the repository root, use Python 3.12 and the installed FireDesignPy 0.1.0rc1 package with StructDesignPy 0.1.0rc7.

```console
python -m unittest discover -s verification -v
```

## Checks in this repository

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

**NOT_ASSIGNED.** The example uses synthetic inputs. No material calibration, furnace test or external solver result is included. Experimental comparisons require a specimen identifier, measurement location, units, time origin, treatment of missing samples, model version and a documented right to redistribute the data. Keep numerical comparisons and laboratory observations in separate series. No experimental acceptance threshold is defined here.

[Offline guide](../docs/index.html) · [Example input](../examples/protected_tube/draft.json) · [AI drafting exercise](../examples/protected_tube/PROMPT.md)
