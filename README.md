# FireDesignPy

FireDesignPy connects building fire exposure, sectional heat transfer and structural response. This repository is a private staging area for a reviewed release.

## Planned Python distribution

The proposed distribution name is `firedesignpy`. One installation will provide these imports.

| Python import | Responsibility |
| --- | --- |
| `firedesign` | Project geometry, analysis workflows and accepted results |
| `fireexchange` | Exchange of temperature fields and related data |
| `firethermalpy` | Sectional heat transfer and thermal properties |
| `firestructpy` | Structural fire analysis |

The companion [StructDesignPy](https://github.com/structfire-lab/StructDesignPy) distribution provides the structural engine. Use a clean environment for the combined package. Older component distributions own some of the same Python paths.

Use `importlib.metadata.version("firedesignpy")` to identify an installed combined distribution. The historical `firestructpy.__version__` value belongs to the protected engine snapshot.

## Status

No public release or license grant is included here. The project is under development. Reported software checks do not establish suitability for design or life-safety decisions. Experimental validation is unassigned and production use remains on hold.
