# Methods and verification

## Transfer between section meshes

For receiver $F_i$ with area $A_i$, donor triangles $D_j$ and their piecewise-linear temperature $T_h$, use
$$T_i=A_i^{-1}\sum_j\int_{F_i\cap D_j}T_h\,dA.$$
The overlap integral follows by subdividing the polygons and integrating each affine function at the subtriangle centroid. Complete coverage and compatible materials are required. Summing $A_iT_i$ preserves the temperature integral. A lumped receiver at height $y_i$ generally loses the contribution of $(y-y_i)T_h$ to the first moment. This is a study derivation using affine interpolation and area moments. See [the transfer chapter](../docs/transfer.html) for sources and [2] for background on fiber heat transfer.

For an elastic prismatic beam with constant Young's modulus $E$, coefficient of thermal expansion $\alpha$, length $L$ and centroidal second moment $I$, let $e_0,e_1$ be the mapped minus directly integrated zeroth and first temperature moments. The restrained axial-force difference is $-E\alpha e_0$. The signed midspan difference for the stated simple supports and uniform longitudinal field is $\alpha L^2 e_1/(8I)$ in the example convention. The sum of absolute cell contributions bounds its magnitude. This check does not establish convergence of the heat solution.

## Equal temperature moments

The section study [9] joins depth readings linearly, continuing the nearest value beyond the outer readings. Each flange and the web use 96 strips. Set $B_i=(1,-y_i)$ where $y_i$ is positive upward from mid-depth, $W=\mathrm{diag}(A_i)$, and $\theta_i=T_i-20$ in degrees Celsius. Solve
$$(B^\mathsf{T} W B)c=B^\mathsf{T} W\theta,\qquad T^{eq}=20+B c.$$
Here $c$ contains the temperature intercept relative to 20 °C and signed gradient. The two residual moments vanish on this discrete grid. Temperature-dependent stiffness, expansion and plastic history can still give different responses. Each final temperature field is approached in 6, 12 or 24 proportional steps from 20 °C under zero section force and moment. These paths do not reconstruct the measured heating history.

## Furnace calculations

Both thermal meshes have 256 steel and 816 cover triangles and 623 nodes. Steel and cover share interface nodes. The steel section uses rectangular parts without fillets. The structural model includes cover weight and excludes cover stiffness. Direct exposure uses convection at 25 W/(m² K) and resultant emissivity 0.7. The opening model reduces radiation geometrically. The research exchange model solves the open recesses separately. WK09 includes all three exposures and WK12 includes direct exposure. Temperature integration uses 3 s increments with 15 s output. Region temperatures are area weighted.

Six corotational members with axial enrichment use three integration points and 3/22/3 steel strips through the lower flange, web and upper flange. A pin and roller support the span. Preload precedes heating. The 4.0 m contrast preserves the original lumped dead loads before inserting the two new nodes. Each outer 0.25 m element stays at the initial temperature. Both yield strengths change together in the ±10% runs. Structural increments change from 15 s to 3 s after 1,185 s for unmodified measured inputs including the short case and after 795 s for other cases, including yield sensitivity. The coupon controls use 1,185 s for measured input and 795 s for direct exposure.

For region areas $a_k$ and temperatures $T_k$, let $\bar T=\sum a_kT_k/\sum a_k$. Combine one mean with the other field's deviations $T_k-\bar T$. In the calculated-mean and measured-deviation case only, the initial temperature floors each region. This can shift the early mean. These are prescribed inputs for sensitivity analysis.

Sheet 12a note (a) refers to Sheet 84 and Sheet 84 note (a) refers back to test 12 [14]. The records do not identify a shared heat number or coupon location. Divide the applied stress at 2% mechanical strain by 267 MPa and scale the flange and web yield strengths separately. Use linear interpolation between observations at a single nominal heating rate. Connect to the reference curve at 400 °C below the observations and at 1,000, 900 or 700 °C above them for 5, 10 or 20 °C/min, respectively. These bridges are assumptions. Other properties retain the reference model [5–7].

### Temperatures at the displacement limit

Find the first pair of accepted displacements bracketing −150 mm relative to the preloaded state. Interpolate time linearly between those steps, then interpolate the applied region temperatures at that time. The lower flange column is the value used in Tables 4 and 5. A blank crossing indicates that the history did not reach the limit. The reported temperatures are derived values, including cases driven by measured regional inputs. These rows describe structural predictions. The experimental rows of the tables require the original records [14].

The two additional WK09 runs both prescribe measured regional temperatures. One inserts nodes 0.25 m from each end and holds the two outer elements at the initial temperature. The other heats the entire span and bisects each of the six original elements (subdivisions = 2). Both retain the loads at the original nodes. The shorter exposure and finer discretization are separate changes.

### WK09 thermocouples

Project the eleven sensor locations [14, Sheets 9a and 9b] onto the same two-dimensional section. Let B and D denote flange width and section depth, and let t denote flange thickness. Transverse position is measured from the web centerline and height from the bottom surface. F1, F2 and F4 use (B/4, t/2), F6 and F7 use (−B/4, t/2), W1–W4 use (0, D/2), and F3 and F5 use (B/4, D−t/2). Interpolate nodal temperatures with triangle shape functions at each recorded time. Sensors at different span positions remain distinct observations even when their projections coincide.

The pooled mean absolute error (MAE) averages 99 absolute differences between predicted and measured temperatures. For a regional MAE, first average the signed differences over the sensors in that region at each time. Then average the nine absolute values. Thus the pooled MAE cannot be reconstructed by weighting the three regional MAEs. Numerical temperature differences in °C have the same magnitude in K.

## Errors and stopping rules

Use negative downward displacement relative to the loaded state. With prediction $u_j$ and sign-aligned observation $v_j$ at $n$ common readings, $e_j=u_j-v_j$. Report mean signed error $\sum e_j/n$, MAE $\sum |e_j|/n$, RMSE $\sqrt{\sum e_j^2/n}$ or maximum absolute error $\max |e_j|$ as labeled. A positive signed displacement error indicates less downward movement. The first −150 mm crossing is linearly interpolated between accepted steps. It is a comparison threshold. The seven-reading MAE is blank if the history ends early.

For DIN [10], retain the failed heating cases. Example 2 uses half the listed division count along each axis of the quarter square, with two insulated symmetry cuts. No alternative weighting or retries are included. Example 7 reports the hot surface from the material law separately from layer resultants. For Jiang and Usmani [13], Figs. 7 and 9 motivate the longitudinal field. The drivers use element-midpoint values, with a uniform control.

## References

Numbers follow the study methods bibliography.

2\. Jeffers AE, Sotelino ED (2009) Fiber heat transfer element for modeling the thermal response of structures in fire. J Struct Eng 135(10):1191–1200. https://doi.org/10.1061/(ASCE)ST.1943-541X.0000043

5\. European Committee for Standardization (2005) EN 1993-1-2 Eurocode 3: design of steel structures. Part 1-2: general rules: structural fire design. CEN, Brussels

6\. British Standards Institution (2024) BS EN 1993-1-2:2024 Eurocode 3: design of steel structures. Part 1-2: structural fire design. British Standards Institution, London

7\. British Standards Institution (2026) BS EN 1994-1-2:2026 Eurocode 4: design of composite steel and concrete structures. Part 1-2: structural fire design. British Standards Institution, London

9\. Cooke GME (1987) The structural response of steel I-section members subjected to elevated temperature gradients across the section. Dissertation, City University London. https://openaccess.city.ac.uk/id/eprint/8337/

10\. DIN (2010) DIN EN 1991-1-2/NA:2010-12 National Annex: Eurocode 1: actions on structures. Part 1-2: general actions: actions on structures exposed to fire. Beuth, Berlin. https://www.dinmedia.de/de/norm/din-en-1991-1-2-na/132956234

13\. Jiang L, Usmani A (2018) Computational performance of beam-column elements in modelling structural members subjected to localised fire. Eng Struct 156:490–502. https://doi.org/10.1016/j.engstruct.2017.11.008

14\. Wainman DE, Kirby BR (1988). Compendium of UK Standard Fire Test Data, Unprotected Structural Steel, Vol. 1. British Steel Corporation. Data Sheets 9, 12 and 84.
