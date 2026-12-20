# FireDesignPy

FireDesignPy connects building fire exposure, sectional heat transfer and structural response.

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

## Installation

Use a clean environment with Python 3.12 or later.

```console
python -m pip install "firedesignpy==0.1.0rc1"
python -m pip check
```

## Installation checks

This candidate requires the matching `structdesignpy==0.1.0rc7` distribution.
Check the installed versions with the following imports.

```python
from importlib.metadata import version

import firedesign
import fireexchange
import firestructpy
import firethermalpy

assert version("firedesignpy") == "0.1.0rc1"
assert version("structdesignpy") == "0.1.0rc7"
```

The thermal material functions have individual temperature ranges and modeling
assumptions. A successful import provides no evidence of structural fire resistance.
Review the material model, exposure, constraints, mesh and convergence for each use.

## License and scope

The original engine code is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The full text is included in the distribution. Dependencies retain their own licenses.
This license does not grant rights to third-party standards, publications, or
experimental datasets. Private validation records and external solver outputs
are excluded.

This release candidate is intended for research and evaluation. Formal validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
