"""Report graphics for one sequence. SVG and PNG share the same drawing commands."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from itertools import pairwise
from xml.etree.ElementTree import Element, SubElement, tostring

from .series import Series

WIDTH, HEIGHT = 1080, 600
LEFT, RIGHT, TOP, BOTTOM = 138, 1012, 155, 485
INK, MUTED, RULE = "#15344c", "#465f75", "#dae5ec"


def label(language, ko, en):
    return {"ko": ko, "en": en, "both": ko + " / " + en}[language]


def number(n, digits=12):
    if not n:
        return "0"
    value = format(n.normalize(), f".{digits}g")
    if -5 <= n.adjusted() < digits:
        return format(Decimal(value).normalize(), "f")
    return value.replace("E", "e")


def _ticks(a, b, count):
    # Equal intervals anchored to the plotted range. Increase precision
    # before formatting so that large offsets do not collapse adjacent labels.
    ticks = [a + (b - a) * i / count for i in range(count + 1)]
    for precision in range(5, 29):
        captions = [number(v, precision) for v in ticks]
        if len(set(captions)) == count + 1 and max(map(len, captions)) <= 14:
            return captions
    raise ValueError("Tick labels are too close for this plot")


def _scene(s, lang):
    def tr(ko, en):
        return label(lang, ko, en)

    unit = "°C"
    title = tr("온도 이력", "Temperature")
    accent = "#bc4816"
    series = "T"
    root = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(WIDTH),
            "height": str(HEIGHT),
            "viewBox": f"0 0 {WIDTH} {HEIGHT}",
            "role": "img",
            "aria-label": f"{title} · {s.point} · {series} ({unit})",
        },
    )
    SubElement(root, "title").text = root.get("aria-label")

    def element(tag, **attrs):
        return SubElement(
            root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
        )

    def text(x, y, caption, size=16, color=INK, anchor="start", weight=400):
        element(
            "text",
            x=x,
            y=y,
            fill=color,
            font_family="Segoe UI, Malgun Gothic, sans-serif",
            font_weight=weight,
            font_size=size,
            text_anchor=anchor,
        ).text = caption

    def line(x, y, u, v, color=RULE, width=1):
        element("line", x1=x, y1=y, x2=u, y2=v, stroke=color, stroke_width=width)

    element("rect", x=0, y=0, width=WIDTH, height=HEIGHT, fill="#ffffff")
    element("rect", x=38, y=35, width=6, height=50, fill=accent)
    text(60, 57, title, 25, INK, weight=700)
    text(
        60,
        84,
        f"{s.point}   ·   {series} ({unit})   ·   n = {len(s.samples)}",
        16,
        MUTED,
    )
    times, values = zip(*s.samples)
    t0, t1 = times[0], times[-1]
    low, high = min(values), max(values)
    for right, val, name in [
        (760, low, tr("최소", "Min")),
        (1038, high, tr("최대", "Max")),
    ]:
        text(right, 45, name, 14, MUTED, "end")
        text(right, 74, f"{number(val, 10)} {unit}", 19, accent, "end", 700)
        text(
            right,
            96,
            f"t = {number(times[values.index(val)], 10)} {s.time_unit}",
            14,
            MUTED,
            "end",
        )
    line(38, 112, 1042, 112)
    text(LEFT, 140, f"{series} ({unit})", 16, INK, weight=600)
    span = high - low
    if not span:
        span = max(abs(low) / 5, Decimal(1))
    target = span / 6
    power = Decimal(10) ** target.adjusted()
    step = next(power * v for v in (1, 2, Decimal("2.5"), 5, 10) if power * v >= target)
    lo = ((low - span / 50) / step).to_integral_value(rounding=ROUND_FLOOR) * step
    hi = ((high + span / 50) / step).to_integral_value(rounding=ROUND_CEILING) * step
    steps = int((hi - lo) / step)

    def px(t):
        return round(LEFT + float((t - t0) / (t1 - t0)) * (RIGHT - LEFT), 5)

    def py(v):
        return round(BOTTOM - float((v - lo) / (hi - lo)) * (BOTTOM - TOP), 5)

    for i, tick in enumerate(_ticks(lo, hi, steps)):
        y = BOTTOM - i * (BOTTOM - TOP) / steps
        line(LEFT, y, RIGHT, y)
        text(LEFT - 12, y + 5, tick, 14, MUTED, "end")
    for i, tick in enumerate(_ticks(t0, t1, 6)):
        x = LEFT + i * (RIGHT - LEFT) / 6
        line(x, TOP, x, BOTTOM)
        text(x, BOTTOM + 25, tick, 14, MUTED, "middle")
    if lo < 0 < hi:
        line(LEFT, py(0), RIGHT, py(0), "#8399a9", 1.8)
    line(LEFT, TOP, LEFT, BOTTOM, MUTED)
    line(LEFT, BOTTOM, RIGHT, BOTTOM, MUTED)
    points = [(px(t), py(v)) for t, v in s.samples]
    if any(a[0] >= b[0] for a, b in pairwise(points)):
        raise ValueError("Time separation is below the drawing resolution")
    element(
        "polyline",
        points=" ".join(f"{x},{y}" for x, y in points),
        fill="none",
        stroke=accent,
        stroke_width=3,
        stroke_linejoin="round",
    )
    for i, (x, y) in enumerate(points):
        element(
            "circle",
            cx=x,
            cy=y,
            r=4 if len(points) <= 80 else 2,
            fill=accent,
            stroke="white",
            stroke_width=1,
            data_index=i,
        )
    text(
        (LEFT + RIGHT) // 2,
        545,
        tr("시간", "Time") + f" ({s.time_unit})",
        17,
        INK,
        "middle",
        600,
    )
    text(38, 578, tr("입력 표본 · 직선 연결", "Samples · linear segments"), 13, MUTED)
    text(1042, 578, "SHA-256   " + s.digest, 12, MUTED, "end")
    return root


def scene(series: Series, lang: str) -> Element:
    """Create a scene using displayed times, sign and unit. Preserve all source rows."""
    with localcontext() as ctx:
        ctx.prec = 40
        return _scene(series, lang)


def svg(root: Element) -> bytes:
    """Serialize the internally generated graphic without script or external assets."""
    return tostring(root, encoding="utf-8")
