# FireDesignPy

FireDesignPy connects building fire exposure, sectional heat transfer and structural response. This repository is a private staging area for a reviewed release.

## Python distribution candidate

The proposed distribution name is `firedesignpy`. One installation provides these imports.

| Python import | Responsibility |
| --- | --- |
| `firedesign` | Project geometry, analysis workflows and accepted results |
| `fireexchange` | Exchange of temperature fields and related data |
| `firethermalpy` | Sectional heat transfer and thermal properties |
| `firestructpy` | Structural fire analysis |

The companion [StructDesignPy](https://github.com/structfire-lab/StructDesignPy) distribution provides the structural engine. Use a clean environment for the combined package. Older component distributions own some of the same Python paths.

Use `importlib.metadata.version("firedesignpy")` to identify an installed combined distribution. The historical `firestructpy.__version__` value belongs to the protected engine snapshot.

## Installation checks

This candidate requires the matching `structdesignpy==0.1.0rc7` distribution.
Use a new Python 3.12 environment with the reviewed wheels and their dependencies.
Check the installed versions with `python -m pip check` and the following imports.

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

## Source and review status

The proposed license for the engine source in this private review is
[Apache License 2.0](LICENSE). The license text and distribution metadata are
staged for review. Confirm ownership, third-party permissions and applicable
notices before merging or publishing this candidate. The review excludes
experimental datasets, private validation records and external solver outputs.

Python 3.12 or later is required. The package carries a private classifier.
No release has been published from this candidate. Experimental validation
is unassigned and production use is on hold. Independent engineering review is
required before any design use.
