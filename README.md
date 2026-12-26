# FireDesignPy

FireDesignPy connects building fire exposure, sectional heat transfer and structural response.

[Program overview](https://structfire-lab.github.io/FireDesignPy/overview.html) · [한국어 프로그램 구성](https://structfire-lab.github.io/FireDesignPy/ko/overview.html) · [한국어 예제](https://structfire-lab.github.io/FireDesignPy/ko/index.html) · [한국어 이론 매뉴얼](https://structfire-lab.github.io/FireDesignPy/ko/theory.html)

## Python distribution

The distribution name is `firedesignpy`. One installation provides these imports.

| Python import | Responsibility |
| --- | --- |
| `firedesign` | Project geometry, analysis workflows and accepted results |
| `fireexchange` | Exchange of temperature fields and related data |
| `firethermalpy` | Sectional heat transfer and thermal properties |
| `firestructpy` | Structural fire analysis |

The companion StructDesignPy distribution provides the structural engine. Use a clean environment for the combined package. Older component distributions own some of the same Python paths.

Use `importlib.metadata.version("firedesignpy")` to identify an installed combined distribution. The historical `firestructpy.__version__` value belongs to the protected engine snapshot.

## Displacement and rate screening

Use firedesign.response.screen to check signed displacements (mm, positive upward) at recorded times (s). Supply a limit in mm and rate in mm/min. Set strict=True for simultaneous strict exceedance. The slope belongs to an interval. This does not determine a regulatory fire rating. See verification/window_trial.py for a synthetic fixed-grid case.

## Installation

Use Python 3.12 or later in a clean environment. Run these commands in the FireDesignPy rc7 checkout to install the matching StructDesignPy rc10 source and the example dependencies.

```console
python -m pip install "structdesignpy @ https://github.com/structfire-lab/StructDesignPy/archive/35ca64b19e1f85648825373bf375c03ce51294ba.zip" ".[test,section-history]"
python -m pip check
python -m examples.results.two_bay
```

| FireDesignPy | StructDesignPy | Environment |
|---|---|---|
| 0.1.0rc7 source | 0.1.0rc10 | This checkout with the companion above |
| 0.1.0rc6 | 0.1.0rc10 | Previous fire package with the same structural dependency |
| 0.1.0rc5 | 0.1.0rc9 | Previous pair in a separate environment |
| 0.1.0rc4 | 0.1.0rc8 | Earlier PyPI pair in a separate environment |

For the earlier release use `python -m pip install "firedesignpy==0.1.0rc4" "structdesignpy==0.1.0rc8"` and its matching examples. Do not discard a seventh coordinate to migrate a model.

## Interval data and heating steps

See the [interval example](docs/overview.html#flux) for inward-positive flux across uneven time intervals. The planar heating step also accepts an optional linear residual correction. Both features work independently.

## Getting started

| Task | Entry point | Scope |
|---|---|---|
| Compare observations | `firedesign.response.paired` and `scores` | Exact positive common times in seconds, signed errors in mm |
| Detect an event | `firedesign.response.crossing` | Recorded downward response, no extrapolation |
| Check thermal transfer | `python -m examples.results.two_bay` | Synthetic first heating of a beam and a shared column |
| Record accepted states | `verification/test_force_based_mesh.py` | Six-coordinate ambient sessions, sealed archive verification |

[Changes](CHANGELOG.md) · [Worked checks](verification/README.md) · [한국어 검산](docs/ko/verification.html)

## Section histories and cuts

See [section checks](https://github.com/structfire-lab/FireDesignPy/blob/main/docs/SECTION_CHECKS.md) for the direct thermal history, equilibrium cut forces and their limits. Run the [verification suite](https://github.com/structfire-lab/FireDesignPy/blob/main/verification/README.md) from the matching checkout.

## Displacement and rate screening

Use firedesign.response.screen to check signed displacements (mm, positive upward) at recorded times (s). Supply a limit in mm and rate in mm/min. Set strict=True for simultaneous strict exceedance. The slope belongs to an interval. This does not determine a regulatory fire rating. See verification/window_trial.py for a synthetic fixed-grid case.

## Installation checks

This candidate requires the matching `structdesignpy==0.1.0rc10` distribution.
Check the installed versions with the following imports.

```python
from importlib.metadata import version

import firedesign
import fireexchange
import firestructpy
import firethermalpy

assert version("firedesignpy") == "0.1.0rc7"
assert version("structdesignpy") == "0.1.0rc10"
```

The thermal material functions have individual temperature ranges and modeling
assumptions. A successful import provides no evidence of structural fire resistance.
Review the material model, exposure, constraints, mesh and convergence for each use.

## Run the examples

Read the example manual online for the [protected steel tube](https://structfire-lab.github.io/FireDesignPy/)
and the [heated beam](https://structfire-lab.github.io/FireDesignPy/beam.html).
The same pages are available offline in the `docs` directory.

Use the examples in the same checkout as the installed candidate. Run the
commands below from its root with the test dependencies installed. The wheel
contains the engine. Examples and verification files live in the repository.

```console
python -m examples.materials
python -m examples.protected_tube review --preview input.html
python -m examples.protected_tube solve tube-results
python -m pytest -q verification
```

Open `input.html` before solving. Use a new output directory and keep the
printed digest separately. Open `tube-results/field.html` to examine the field,
mesh and steel fiber temperatures. The case uses fictional inputs. See the
[example guide](https://structfire-lab.github.io/FireDesignPy/index.html) in a browser for expected results and limits,
or read the [verification notes](https://github.com/structfire-lab/FireDesignPy/blob/main/verification/README.md) on GitHub.

## Compare a sliding support with an axial restraint

Run the same steel beam at room temperature with StructDesignPy, then use
FireDesignPy to transfer a transient temperature field to its section.

```console
python -m examples.beam.ambient
python -m examples.beam solve beam-results
python -m examples.beam verify beam-results DIGEST
```

Replace `DIGEST` with the value printed by the solve command. Open
`beam-results/beam.html` locally. The [beam guide](https://structfire-lab.github.io/FireDesignPy/beam.html) explains
why the supports produce different axial forces and identical deflections
in this first-order model. Both examples use synthetic inputs.

## Material models and references

FireDesignPy implements the following models in Python. The references identify
the sources of the equations and parameters. They do not imply certification,
endorsement, or compliance with every provision of a particular edition.

| Implementation | Source and scope |
| --- | --- |
| `firestructpy.materials.steel` | EN 1993-1-2:2005, Table 3.1 for strength and stiffness reduction factors. BS EN 1993-1-2:2024, Eqs. (5.7)–(5.9) for free thermal strain. |
| `firestructpy.materials.concrete` | BS EN 1994-1-2:2026, Table 5.5 and Figure 5.7 for siliceous concrete. The EC4 compression envelope covers 20–1100 °C. |
| `ETC_EXACT` and `ETC_N2` in the concrete module | [Gernay and Franssen (2012), Fire Safety Journal 51, 1–9](https://doi.org/10.1016/j.firesaf.2012.02.001), Section 4.1, Table 1 and Eqs. (11) and (14). The authors trace the minimum peak strains to the 1995 Eurocode 2 fire design prestandard. |
| `firethermalpy.materials.steel_eurocode` | BS EN 1993-1-2:2024, Sections 5.2.1.2–5.2.1.4 for steel thermal properties. |
| `firethermalpy.materials.concrete_eurocode` | See BS EN 1994-1-2:2026, Section 5 for comparison. The available conductivity, density and moisture options retain earlier modeling assumptions, including different transition rules. |

The ETC point models take instantaneous strain as input. They do not update
creep history or model cooling. The exact inverse covers 20–800 °C and the
quadratic approximation covers 100–800 °C. Check the source comments for
interpolation rules, sign conventions and the applicable strain limits.

## Choosing a starting point

Start with the [heated beam](https://github.com/structfire-lab/FireDesignPy/blob/main/verification/README.md) or the
[heated cantilever](https://github.com/structfire-lab/FireDesignPy/blob/main/docs/HEATED_CANTILEVER.md). Each example describes the
load, thermal field and quantities used for comparison. Record the versions
of both distributions when reporting a result.

The [research module index](https://github.com/structfire-lab/FireDesignPy/blob/main/docs/development/MODULE_STATUS.json) lists
implementation modules marked for research in this source snapshot. A module
may support an example internally without offering a stable direct import.
Code outside the list may also be experimental. Check the documented scope
and limitations of each example before extending it.

## Theory Guide

Browse the [Theory Guide](https://structfire-lab.github.io/FireDesignPy/theory.html) or open the corresponding HTML file in your checkout.
Each equation includes local symbol definitions, units and source links.
Use the [verification index](https://structfire-lab.github.io/FireDesignPy/verification.html) to find its chapter check. The appendix records the
example environment and links to the corresponding source revision.

To run the examples, use the matching installed wheel from a clean
environment. Include the section-history extra. From the repository root, run
`python -I -B verification/check_theory.py`. The same check runs during
the package check for pull requests from this repository.

The checker extracts the Python examples from the local HTML and runs them
as code. Use a trusted checkout. Review changes to the examples and their
citations before updating the corresponding entries in `verification/theory.json`.
The SHA-256 fields cover the UTF-8 example, the JSON-encoded source notes
and references, and the JSON-encoded equations and symbol keys extracted
by `inspect_topic`. Review the meanings and units before changing the hashes.

## License and scope

The original engine code is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The full text is included in the distribution. Dependencies retain their own licenses.
This license does not grant rights to third-party standards, publications, or
experimental datasets. Private validation records and external solver outputs
are excluded.

This release candidate is intended for research and evaluation. Formal validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
