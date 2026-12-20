"""Read-only, self-contained temperature review of a protected quarter mesh."""

import json
from pathlib import Path

import numpy as np

from firedesign.model.thermal_transfer.protected_tube import TubeField, review_tube

from .tube_preview import preview


def _edges(mesh):
    sides = {}
    for (a, b, c), material in zip(mesh.c.tolist(), mesh.m.tolist(), strict=True):
        for pair in ((a, b), (b, c), (c, a)):
            sides.setdefault(tuple(sorted(pair)), []).append(material)
    return [
        edge
        for edge, materials in sides.items()
        if len(set(materials)) > 1
        or (len(materials) == 1 and not (mesh.xy[list(edge)] == 0).all(axis=0).any())
    ]


def _transfer(case, rows):
    from firedesign.model.thermal_transfer.tri3_temperature import (
        prepare_tri3_projection,
    )
    from fireexchange import MemberFrame

    # The protected tube uses 0 steel, 1 concrete, 2 coating and 3 interface.
    mesh = case.mesh
    active = np.flatnonzero(np.isin(mesh.m, (0, 1)))
    source = {"nodes_m": mesh.xy, "triangles": mesh.c, "material_id": mesh.m}
    projection = prepare_tri3_projection(
        **source,
        frame=MemberFrame((0, 0, 0), case.model["local_basis"], np.eye(2), [0, 0]),
        target_vertices_yz_m=mesh.xy[mesh.c[active]],
        target_fiber_id=active,
        target_material_id=mesh.m[active],
        excluded_material_ids=sorted(set(map(int, mesh.m)) - {0, 1}),
    )
    times, values = zip(*rows, strict=True)
    history = projection.project(**source, time_s=times, temperature_C=values)
    expected = np.asarray(values)[:, mesh.c[active]].mean(axis=2)
    delta = np.abs(history.temperature_C - expected)
    return {
        "schema": "fdpy.quarter-fibers/1",
        "time_s": times,
        "mesh_sha256": projection.mesh_sha256,
        "frame_sha256": projection.frame_sha256,
        "excluded_material_ids": projection.excluded_material_ids,
        "max_mean_error_C": float(delta.max()),
        "fibers": [
            {
                "id": f.fiber_id,
                "material": f.material_id,
                "nodes": f.contributions[0].node_ids,
                "centroid_m": f.centroid_yz_m,
                "area_m2": f.area_m2,
            }
            for f in projection.fibers
        ],
        "temperature_C": history.temperature_C.tolist(),
    }


def field_report(frames, **inputs):
    case = review_tube(**inputs)
    mesh = case.mesh
    clock = case.model["thermal"]
    rows = []
    for frame in frames:
        if (
            type(frame) is not TubeField
            or type(frame.nodal_f64le) is not bytes
            or frame.pin != inputs["pin"]
            or type(frame.second) is not int
            or frame.second % clock["step_s"]
            or not 0 <= frame.second <= clock["duration_s"]
            or (rows and rows[-1][0] >= frame.second)
        ):
            raise ValueError("mismatched field reference or time")
        values = frame.temperatures_C
        if len(values) != mesh.n_node or not np.isfinite(values).all():
            raise ValueError("invalid nodal field")
        if not frame.second and not (values == clock["initial_degC"]).all():
            raise ValueError("invalid initial field")
        rows.append([frame.second, values.tolist()])
    if not rows or rows[0][0] != 0:
        raise ValueError("require an initial snapshot")
    transfer = _transfer(case, rows)
    data = [
        mesh.xy.tolist(),
        mesh.c.tolist(),
        _edges(mesh),
        list(map(int, case.probes)),
        rows,
        transfer,
    ]
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    panel = Path(__file__).with_name("field.html").read_text(encoding="utf-8")
    template = preview(**inputs)
    if template.count("<main>") != 1 or panel.count("__DATA__") != 1:
        raise ValueError("unexpected field template")
    page = (
        template.replace("<main>", panel.replace("__DATA__", payload) + "<main>", 1)
        .replace("INPUT REVIEW ·", "FIELD REVIEW ·")
        .replace(
            "Confirm the local axes, heating, material sources and geometry before analysis.",
            "The transfer excludes the coating. No structural response was calculated.",
        )
    )
    return page, transfer
