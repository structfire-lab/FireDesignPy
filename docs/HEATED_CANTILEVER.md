# Check an end-loaded beam heated from below

Run `python -m examples.results.heated_cantilever` from the repository root with
the matching packages available. The example works with FireDesignPy 0.1.0rc4
and the section-history extra. Use the script from this checkout. The earlier
`section_checks` command runs two independent calculations.

## Inputs and mapping

A 2 m cantilever has a 100 mm wide, 160 mm deep solid steel section. Apply
1 kN downward at B and hold the load. Starting at 20 °C, expose only the
bottom edges to gas at 500 °C for 120 s with convection of 25 W/(m² K),
zero emissivity and all other edges insulated. The TRI3 solver takes steps
of at most 2 s. Five output fields at 30 s intervals drive the structural
analysis. Intermediate structural temperatures follow the field interpolation.
The same section history applies along the member.

The example checks the donor against a separately constructed thermal model.
It writes a temporary nodal archive and uses the existing FireExchange
projection with a separate structural roster. Each triangle here owns one
fiber. For an affine temperature field, integrating its three barycentric
shape functions gives equal weights of 1/3. At each of three Gauss stations,
compare every accepted material temperature to this mean using the source
fiber ID. Layout order is deliberately reversed. The section coordinates
(y, z) become (z, −y) in the planar section. Keep history digests in a
separate record when reusing results. A digest alone cannot authenticate
a file supplied with its own replacement digest.

## Independent checks

Use the Euler–Bernoulli end-load solution for a constant stiffness reference.
Integrating M(x) = −P(L − x) twice with zero root rotation and displacement
gives tip displacement −PL³/(3EI). With E = 200 GPa, the eight triangle
centroids give I = Σ Aᵢ zᵢ² = 2.8444444 × 10⁻⁵ m⁴. The initial prediction
is −0.468750 mm. The continuous rectangle gives I = bh³/12 and −0.390625 mm.
The coarse fiber rule increases the predicted magnitude by 20%. Use finer
partitions before drawing conclusions about physical deflections.

| Time (s) | Minimum fiber (°C) | Maximum fiber (°C) | Tip UY (mm) |
|---:|---:|---:|---:|
| 0 | 20.000 | 20.000 | −0.468750 |
| 30 | 20.035 | 21.751 | −0.094089 |
| 60 | 20.131 | 23.236 | +0.219419 |
| 90 | 20.283 | 24.555 | +0.486537 |
| 120 | 20.489 | 25.755 | +0.715995 |

Positive UY is upward from the unloaded position. Greater expansion at the
bottom causes upward curvature. The sampled tip changes sign between 30 and
60 s. The vertical reaction at A remains +1 kN. Taking moments about A in
the current configuration gives the support moment P(L + uₓ,B). With sagging
positive and no intermediate loads, the midchord cut moment is minus half
that reaction moment. This synthetic check covers transfer and force balance.
It establishes neither mesh convergence nor a fire resistance rating.
