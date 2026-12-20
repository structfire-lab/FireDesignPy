"""Shared cold benchmark. This module only needs StructDesignPy and its dependencies."""

from structdesignpy import (
    Dof,
    ElasticFrame2D,
    LinearAnalysis,
    LinearMember,
    LinearStaticModel,
    NodalLoad,
    Support,
)

# Synthetic sharp-corner I section, SI. Global X is along the beam, Y is up.
SPAN, LOAD, E = 4.5, 10_000.0, 200e9
HEIGHT, WIDTH, WEB, FLANGE = 0.240, 0.120, 0.008, 0.012
CLEAR = HEIGHT - 2 * FLANGE
AREA = 2 * WIDTH * FLANGE + CLEAR * WEB
INERTIA = (WIDTH * HEIGHT**3 - (WIDTH - WEB) * CLEAR**3) / 12
# Euler–Bernoulli point load at L/2 with free rotations.
COLD_UY = -LOAD * SPAN**3 / (48 * E * INERTIA)


def cold():
    x = {"A": 0.0, "M": SPAN / 2, "B": SPAN}
    members = [
        LinearMember(
            i + j, (i, j), ElasticFrame2D((x[i], 0), (x[j], 0), E, AREA, INERTIA)
        )
        for i, j in (("A", "M"), ("M", "B"))
    ]
    supports = [Support("A", Dof.UX), Support("A", Dof.UY), Support("B", Dof.UY)]
    model = LinearStaticModel(tuple(x), members, supports)
    result = LinearAnalysis(model).solve_static([NodalLoad("M", Dof.UY, -LOAD)])
    eq = result.equilibrium
    return {
        "mid_uy_m": float(eq.displacement_glb[model.dofs.index("M", Dof.UY)]),
        "left_y_N": float(eq.reaction_glb[model.dofs.index("A", Dof.UY)]),
        "right_y_N": float(eq.reaction_glb[model.dofs.index("B", Dof.UY)]),
    }


if __name__ == "__main__":
    print(cold())
    print("Analytical midspan UY (m)", COLD_UY)
