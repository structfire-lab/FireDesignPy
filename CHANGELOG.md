# Changes

## 0.1.0rc8

T3 section conduction, convection, radiation and one-way coupling to a planar elastic beam.

The companion version is pinned to 0.1.0rc11. The basic package excludes advanced boundary networks, nonlinear member paths, automation and their result interfaces. Preserve the original environment for previous projects.

The section solver is ThermalSolver. ThermalT3 labels the three-node triangle. The new t3_geometry name keeps the original tri3_geometry function and direct-tri3/1 history format.

Viewer Basic is an optional source-only tool. It is outside the solver distribution.

This is a breaking scope change. Never ignore unsupported inputs when migrating models. Earlier changes are available in the [previous changelog](https://github.com/structfire-lab/FireDesignPy/blob/e3de6fe6e1f582c36813c1c602288a8779c118e3/CHANGELOG.md).
