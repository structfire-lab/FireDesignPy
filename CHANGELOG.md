# Changes

## 0.1.0rc5 candidate

- Requires StructDesignPy 0.1.0rc9. The ambient recorder and model association accept six-coordinate sessions. The former mixed session is unsupported. Keep a separate rc4/rc8 environment for its historical models. Review loads, constraints, section assumptions and requested outputs before rebuilding a model.
- Added signed displacement comparisons at exact common times and a diagnostic for first downward threshold crossing. Invalid measurements raise an exception. Missing and interrupted histories are distinct.
- Added manufactured examples for free-section stress and two-bay selective heating. The heated frame uses the section-history extra.
- Added verification of accepted results, archive reads, reversal and thermal transfer. The example threshold is not a design criterion.

See [installation](README.md#installation) and [verification](verification/README.md).
