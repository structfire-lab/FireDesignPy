# Changes

## 0.1.0rc7 candidate

- Keep StructDesignPy 0.1.0rc10 as the required companion.
- Integrate reference heat fluxes on explicit time intervals with fireexchange.intervals.MeanHeatFlux. Supply signed inward-positive means in W/m2 and a common reference temperature.
- Allow one optional correction per finite linear solution that fails a residual check during planar heating. The default remains off. Acceptance and pivot criteria are unchanged.

## 0.1.0rc6

- Requires StructDesignPy 0.1.0rc10. Added a recorded-interval check for downward displacement and rate, including strict comparison and incomplete histories.
- Added a synthetic beam heating example with fixed half-metre windows. A four-element beam with two elements per column can stop at the first heating request. The example records the interruption separately from threshold crossing.
- The solver and its acceptance tolerances are unchanged. No regulatory classification is assigned.

## 0.1.0rc5

- Requires StructDesignPy 0.1.0rc9. The ambient recorder and model association accept six-coordinate sessions. The former mixed session is unsupported. Keep a separate rc4/rc8 environment for its historical models. Review loads, constraints, section assumptions and requested outputs before rebuilding a model.
- Added signed displacement comparisons at exact common times and a diagnostic for first downward threshold crossing. Invalid measurements raise an exception. Missing and interrupted histories are distinct.
- Added manufactured examples for free-section stress and two-bay selective heating. The heated frame uses the section-history extra.
- Added verification of accepted results, archive reads, reversal and thermal transfer. The example threshold is not a design criterion.

See [installation](README.md#installation) and [verification](verification/README.md).
