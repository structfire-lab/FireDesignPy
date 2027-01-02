"""Optional local PNG export of in-memory plot primitives."""

from functools import lru_cache
from io import BytesIO
from xml.etree.ElementTree import Element


def png(root: Element) -> bytes:
    """Rasterize an internal plot at double size. No input SVG or remote fonts."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ValueError("PNG output needs the optional Pillow package") from exc
    scale = 3
    width, height = int(root.attrib["width"]), int(root.attrib["height"])
    image = Image.new("RGB", (width * scale, height * scale), "white")
    pen = ImageDraw.Draw(image)
    korean = any("가" <= c <= "힣" for c in root.attrib["aria-label"])

    @lru_cache(maxsize=16)
    def font(size, bold):
        candidates = [
            "malgunbd.ttf" if bold else "malgun.ttf",
            "NotoSansCJK-Regular.ttc",
            "AppleSDGothicNeo.ttc",
        ]
        if not korean:
            candidates += ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
        for name in candidates:
            try:
                return ImageFont.truetype(name, size * scale)
            except OSError:
                continue
        raise ValueError("Install a suitable local font or use English SVG")

    for node in root:
        a = node.attrib

        def val(k, attrs=a):
            return round(float(attrs[k]) * scale)

        if node.tag == "title":
            continue
        if node.tag == "text":
            anchor = {"start": "ls", "middle": "ms", "end": "rs"}[a["text-anchor"]]
            pen.text(
                (val("x"), val("y")),
                node.text,
                fill=a["fill"],
                font=font(int(a["font-size"]), int(a["font-weight"]) >= 600),
                anchor=anchor,
            )
        elif node.tag == "rect":
            x, y = val("x"), val("y")
            pen.rectangle(
                (x, y, x + val("width") - 1, y + val("height") - 1), fill=a["fill"]
            )
        elif node.tag == "circle":
            x, y, r = val("cx"), val("cy"), val("r")
            pen.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=a["fill"],
                outline=a["stroke"],
                width=val("stroke-width"),
            )
        elif node.tag in ("line", "polyline"):
            points = (
                [(val("x1"), val("y1")), (val("x2"), val("y2"))]
                if node.tag == "line"
                else [
                    tuple(round(float(n) * scale) for n in pt.split(","))
                    for pt in a["points"].split()
                ]
            )
            pen.line(points, fill=a["stroke"], width=val("stroke-width"), joint="curve")
        else:
            raise ValueError("Unsupported plot element")
    out = BytesIO()
    image.resize((width * 2, height * 2), Image.Resampling.LANCZOS).save(
        out, format="PNG", dpi=(300, 300)
    )
    return out.getvalue()
