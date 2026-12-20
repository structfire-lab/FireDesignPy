"""Write a portable, read-only input review. No browser scripts or external assets."""

from firedesign.model.thermal_transfer.protected_tube import review_tube


def _section(c):
    s = c.model["section"]
    outer = s["side_m"] / 2 + s["coating_m"]
    scale = 146 / outer
    steel = s["side_m"] / 2 * scale
    core = steel - s["wall_m"] * scale
    env = c.reference["environment"]
    inner = core - env["interface_m"] * scale
    layers = [
        (146, "#ffcf80"),
        (steel, "#254662"),
        (core, "#8197a7"),
        (inner, "#cbdad7" if s["core"] == "concrete" else "#fff"),
    ]
    rects = "".join(
        f'<rect x="{-r}" y="{-r}" width="{2 * r}" height="{2 * r}" fill="{color}"/>'
        for r, color in layers
    )
    arrows = "".join(
        f'<path transform="rotate({rot})" d="M{x} -173v19m-4 -5 4 5 4 -5" stroke="#c35325" stroke-width="1.8" fill="none"/>'
        for rot in (0, 90, 180, 270)
        for x in (-105, -35, 35, 105)
    )
    # Mirror the actual quarter connectivity. Draw internal triangle edges only once.
    pts = c.mesh.xy * scale
    segments = {
        tuple(sorted((int(i), int(j))))
        for a, b, d in c.mesh.c
        for i, j in ((a, b), (b, d), (d, a))
    }
    edges = "".join(
        f"M{pts[i, 0]:.4f} {pts[i, 1]:.4f}L{pts[j, 0]:.4f} {pts[j, 1]:.4f}"
        for i, j in sorted(segments)
    )
    mirrors = "".join(
        f'<use href="#quarter" transform="scale({a} {b})"/>'
        for a in (-1, 1)
        for b in (-1, 1)
    )
    sensors = "".join(
        f'<circle cx="{pts[i, 0]}" cy="{-pts[i, 1]}" r="4.2" stroke="white" stroke-width="1.6" fill="#006e66"/>'
        for i in c.probes
    )
    label = "Concrete" if s["core"] == "concrete" else "Empty bore"
    return f"""<svg viewBox="-188 -188 376 376" role="img" aria-label="Four heated sides, local y right, z up">
    <defs><path id="quarter" stroke="#143b56" stroke-width=".38" fill="none" d="{edges}"/></defs>
    {rects}{arrows}<g class="mesh">{mirrors}</g>{sensors}
    <g text-anchor="middle" font-size="11" fill="#173649">
    <text y="-8" font-weight="700">{label}</text><text y="10">Local +y →</text><text y="26">+z ↑</text></g></svg>"""


def preview(draft, *, reference, pin, files):
    c = review_tube(draft, reference=reference, pin=pin, files=files)
    s = c.model["section"]
    t = c.model["thermal"]
    env = c.reference["environment"]
    seconds, gas = c.gas
    peak = max(gas)
    line = " ".join(
        f"{16 + 368 * x / seconds[-1]:.2f},{92 - 76 * y / max(1.0, peak):.2f}"
        for x, y in zip(seconds, gas, strict=True)
    )

    def metric(name, value):
        return f"<div><span>{name}</span><b>{value}</b></div>"

    items = "".join(
        metric(k, x)
        for k, x in [
            ("Tube width", f"{1000 * s['side_m']:g} mm"),
            ("Steel wall", f"{1000 * s['wall_m']:g} mm"),
            ("Spray thickness", f"{1000 * s['coating_m']:g} mm"),
            ("Coating layers", env["coating_layers"]),
            ("Quarter mesh", f"{len(c.mesh.c):,} TRI3"),
            ("Initial temperature", f"{t['initial_degC']:g} °C"),
            ("Convection", f"{env['h_W_m2K']:g} W/(m²·K)"),
            ("Emissivity", env["emissivity"]),
            ("Interface", f"{env['interface_m'] * 1000:g} mm"),
            ("Time step", f"{t['step_s']} s"),
        ]
    )
    ranges = "".join(
        metric(k, f"{a.temperature_C[0]:g}–{a.temperature_C[-1]:g} °C")
        for k, a in zip(
            (
                ["Steel", "Coating"]
                if s["core"] == "empty"
                else ["Steel", "Concrete", "Coating", "Interface"]
            ),
            c.properties.values(),
            strict=True,
        )
    )
    if c.reference["basis"] != "synthetic":
        raise ValueError("expected a synthetic review")
    note = "Fictional input for software verification."
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FDPy Viewer · Protected section</title><style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1240px;background:white;color:#192531;font:14px/1.45 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}}
header,article div,footer{{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}}
header{{align-items:center;background:#202e40;color:white;border-bottom:3px solid #7499bb;padding:9px 19px;font-size:12px}}header span:first-child{{font-weight:700;font-size:17px}}
main,.fieldLayout{{display:grid;grid-template-columns:1.4fr 1fr;margin:0 18px;border:1px solid #b6c1ce}}
section,article{{min-width:0;padding:14px 18px}}article{{border-left:1px solid #b6c1ce;background:#f4f6f8}}
h1{{font-size:21px;margin:12px 18px}}h2{{font-size:15px;margin:0 0 10px;padding-bottom:6px;border-bottom:1px solid #99adc1}}
svg,canvas{{width:100%;display:block;max-width:540px;margin:auto}}article div{{border-bottom:1px solid #d6dde5;padding:5px 0}}
article span,footer,small{{color:#45596d}}.mesh{{display:none}}section:has(input:checked) .mesh{{display:inline;opacity:.55}}
label{{float:right;color:#154e95}}input{{accent-color:#154e95}}aside{{border-left:3px solid #996520;color:#57462b;padding:3px 12px;margin:14px 18px}}
footer{{border-top:1px solid #b6c1ce;padding:10px 18px;font-size:12px;overflow-wrap:anywhere}}p{{margin:6px 0}}
@media(max-width:740px){{main,.fieldLayout{{grid-template-columns:1fr;margin:0 8px}}article{{border-left:0;border-top:1px solid #b6c1ce}}}}
</style><header><span>FDPy Viewer</span><span>INPUT REVIEW · {c.reference["basis"].upper()}</span></header>
<h1>Protected square tube</h1><main><section><label><input type="checkbox"> Mesh</label><h2>Section &amp; exposure</h2>
{_section(c)}
<p>Orange · sprayed protection &amp; heat exposure</p><p>Blue · steel &nbsp; Teal · face and corner probes</p>
<small>Mirrored quarter model · {("adiabatic bore" if s["core"] == "empty" else "equivalent interface")} · local coordinates</small>
</section><article><h2>Model inputs</h2>{items}<h2 style="margin-top:16px">Furnace temperature</h2>
<svg viewBox="0 0 400 103" aria-label="Gas temperature versus time"><path stroke="#b2c7cd" fill="none" d="M16 8V92H384"/>
<polyline stroke="#ce5c26" stroke-width="2.5" fill="none" points="{line}"/></svg>
<div><span>0–{seconds[-1]:g} s</span><b>Peak {peak:g} °C</b></div>
<h2 style="margin-top:16px">Table ranges</h2>{ranges}</article></main>
<aside>{note} Confirm the local axes, heating, material sources and geometry before analysis.</aside>
<footer><span>Reference SHA-256 · {pin}</span><b>Research example · No design approval</b></footer></html>"""
