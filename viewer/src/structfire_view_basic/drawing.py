"""Script-free drawings. Input forces use global +X to the right and +Y up."""

from decimal import Decimal
from hashlib import sha256
from importlib.resources import files

from .reader import read

LOCATIONS = {
    "left": ("왼쪽 지점", "Left support"),
    "right": ("오른쪽 지점", "Right support"),
    "load": ("하중", "Load"),
    "span": ("경간", "Span"),
    "section": ("단면", "Section"),
    "fire": ("가열 조건", "Exposure"),
}
ISSUES = {
    "boolean": ("논리값은 허용되지 않습니다", "Boolean value"),
    "missing": ("필수값 누락", "Missing value"),
    "unit": ("수치와 단위를 확인하세요", "Check number and unit"),
    "invalid": ("허용하지 않는 값", "Unsupported value"),
    "range": ("양수가 필요합니다", "Positive value required"),
    "outside": ("경간 바깥의 위치", "Outside the span"),
    "midspan": ("중앙 집중하중만 지원합니다", "Midspan load required"),
    "conflict": ("하중 크기 불일치", "Inconsistent magnitude"),
    "sign": ("하중 방향 불일치", "Inconsistent direction"),
    "grid": ("시간 간격 불일치", "Inconsistent time steps"),
    "interval": ("출력 간격 불일치", "Inconsistent output interval"),
}


def pair(ko, en):
    return f'<span lang="ko">{ko}</span> <span lang="en">{en}</span>'


def quantity(x, kind, tag="span", attrs=""):
    factors = {"length": ((1, "mm"), (1000, "m")), "force": ((1, "N"), (1000, "kN"))}

    def display(divisor, symbol):
        n = Decimal(str(x)) / divisor
        return f"{format(n.normalize(), 'f')} {symbol}"

    return "".join(
        f'<{tag} class="{mode}" {attrs}>{display(*spec)}</{tag}>'
        for mode, spec in zip(("fine", "metric"), factors[kind])
    )


def section(heat):
    # Each segment is the exposed boundary of the nominal 240 x 120 x 8 x 12 mm section.
    pts = [
        (0, 0),
        (120, 0),
        (120, 12),
        (64, 12),
        (64, 228),
        (120, 228),
        (120, 240),
        (0, 240),
        (0, 228),
        (56, 228),
        (56, 12),
        (0, 12),
    ]
    faces = [
        "top",
        "right",
        "recess",
        "right",
        "recess",
        "right",
        "bottom",
        "left",
        "recess",
        "left",
        "recess",
        "left",
    ]
    edges = "".join(
        f'<path class="hot" data-face="{face}" d="M{x} {y}L{u} {v}"/>'
        for (x, y), (u, v), face in zip(pts, pts[1:] + pts[:1], faces)
        if face in heat
    )
    path = " ".join(f"{x},{y}" for x, y in pts)
    return f'<svg class="cross" viewBox="-18 -14 156 268" aria-label="가열면 / Exposed faces"><polygon points="{path}" fill="#b7c9d7" stroke="#385877"/>{edges}</svg>'


def elevation(v, bad):
    art = []

    def line(path, color="#365776", width=2):
        art.append(
            f'<path d="{path}" stroke="{color}" stroke-width="{width}" fill="none"/>'
        )

    def label(x, y, value, cls=""):
        art.append(f'<text class="{cls}" x="{x}" y="{y}">{value}</text>')

    line("M66 214H694", "#163c5e", 10)
    for key, x, name in [("left", 66, "A"), ("right", 694, "B")]:
        label(x, 193, name)
        if key not in bad:
            line(f"M{x} 220l-16 22h32Z")
            if key == "right":
                for dx in (-9, 9):
                    art.append(
                        f'<circle cx="{x + dx}" cy="247" r="4" fill="white" stroke="#365776" stroke-width="2"/>'
                    )
            y = 253 if key == "right" else 244
            line(
                f"M{x - 25} {y}h50m-42 0l-6 7m16 -7l-6 7m16 -7l-6 7m16 -7l-6 7m16 -7l-6 7"
            )
    line("M66 269v38m628 0v-38M66 295H694M73 288l-14 14m628 0l14 -14", "#7990a6", 1.6)
    if "span" not in bad:
        art.append('<rect x="262" y="275" width="236" height="40" fill="white"/>')
        art.append(quantity(v["span"], "length", "text", 'x="380" y="302"'))
    if not {"load", "span"} & bad:
        for k in ("fx", "fy"):
            force = v[k]
            if not force:
                continue
            y = (222 if force > 0 else 206) if k == "fy" else 195
            angle = (
                (0 if force > 0 else 180) if k == "fx" else (-90 if force > 0 else 90)
            )
            art.append(
                f'<g data-force="{k}" transform="translate(380 {y}) rotate({angle})"><path d="M-62 0H-8M-22 -7L-8 0L-22 7" stroke="#087873" stroke-width="4" fill="none"/></g>'
            )
            x = 380 if k == "fy" else (222 if force > 0 else 538)
            y = (102 if force < 0 else 147) if k == "fy" else 178
            if force > 0 and k == "fy":
                y = 265
                x = 478
            art.append(quantity(force, "force", "text", f'x="{x}" y="{y}"'))
    line("M80 82V34l-5 10m5 -10l5 10M80 82h48l-10 -5m10 5l-10 5")
    label(80, 24, "Y")
    label(145, 88, "X")
    for group, (x, y) in {
        "left": (66, 238),
        "right": (694, 238),
        "load": (380, 162),
        "span": (380, 295),
    }.items():
        if group in bad:
            art.append(f'<circle cx="{x}" cy="{y}" r="16" fill="#bd3522"/>')
            label(x, y + 6, "!", "warning")
    return (
        '<svg class="beam" viewBox="0 0 760 330" aria-label="보 입력도 / Beam elevation">'
        + "".join(art)
        + "</svg>"
    )


def draw(data: bytes) -> tuple[str, int]:
    """Return a self-contained drawing and issue count. Refuse unknown profiles and fields."""
    v, _, issues = read(data)
    bad = {i["group"] for i in issues}
    css = files(__package__).joinpath("screen.css").read_text(encoding="utf8")
    title = pair("가열보", "Heated beam")
    name = "FDPy"
    mark = files(__package__).joinpath(f"{name.lower()}.svg").read_text(encoding="utf8")
    warnings = ""
    for i in issues:
        message = ISSUES.get(i["code"], ("지원 범위 확인", "Check supported range"))
        warnings += f'<li><a href="#{i["group"]}">{pair(*LOCATIONS[i["group"]])} · <code>/{i["field"]}</code></a> {pair(*message)}</li>'
    status = ("<ul>" + warnings + "</ul>") if warnings else ""

    def item(key, content):
        failed = key in bad
        val = pair("확인 필요", "Check input") if failed else content()
        return f'<div class="item {"bad" if failed else ""}" id="{key}"><dt>{pair(*LOCATIONS[key])}</dt><dd>{val}</dd></div>'

    cards = item("left", lambda: pair("힌지", "Pin") + " · UX UY") + item(
        "right", lambda: pair("롤러", "Roller") + " · UY"
    )
    cards += item("span", lambda: quantity(v["span"], "length"))
    cards += item(
        "load",
        lambda: (
            "Fx "
            + quantity(v["fx"], "force")
            + " · Fy "
            + quantity(v["fy"], "force")
            + (
                "<br>x = " + quantity(v["position"], "length")
                if "span" not in bad
                else ""
            )
        ),
    )

    def heat_view():
        faces = v["heat"]
        desc = (
            pair("상면 가열", "Top exposed")
            if "top" in faces
            else pair("상면 비가열", "Top unexposed")
        )
        return (
            section(faces)
            + '<b class="fire">'
            + pair("주황색 가열면", "Orange · heated")
            + "</b><br>"
            + desc
            + "<br>"
            + quantity(v["depth"], "length")
            + " × "
            + quantity(v["width"], "length")
            + "<br>tw = "
            + quantity(v["web"], "length")
            + " · tf = "
            + quantity(v["flange"], "length")
            + "<br>"
            + pair("단면 해석 안내", "Section guide")
            + " · ThermalSolver / ThermalT3"
        )

    cards += item("section", heat_view)

    def conditions():
        return (
            f"ISO 834 · {v['initial']} °C<br>{pair('가열 시간', 'Duration')} {v['duration']} s<br>Δt = {v['step']} s"
            + (
                f"<br>{pair('출력', 'Output')} {v['output_interval']} s"
                if "output_interval" in v
                else ""
            )
        )

    cards += item("fire", conditions)
    return (
        f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{name} Viewer · Input</title><style>{css}</style></head><body>
<header><strong>{mark}{name} Viewer</strong><small>{pair("입력도", "Input drawing")}</small></header>
<main><input type="radio" id="both" name="lang" checked><label for="both">한글 + EN</label>
<input type="radio" id="ko" name="lang"><label for="ko">한국어</label>
<input type="radio" id="en" name="lang"><label for="en">English</label>
<input type="radio" id="metric" name="units" checked><label for="metric">m · kN</label>
<input type="radio" id="fine" name="units"><label for="fine">mm · N</label>
<article><h1>{title}</h1>{status}<div class="layout"><div><figure>{elevation(v, bad)}
<figcaption>{pair("개념도 · 하중 크기와 무관한 화살표", "Schematic · arrows not to scale")}</figcaption></figure>
<p>{pair("입력 검토용 · 해석 및 설계 승인 없음", "Input review only · no analysis or design approval")}</p></div>
<dl>{cards}</dl></div><footer>SHA-256 · {sha256(data).hexdigest()}</footer></article></main></body></html>""",
        len(issues),
    )
