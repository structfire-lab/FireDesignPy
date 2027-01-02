"""Self-contained time plots. The browser never runs code or reads a source file."""

from base64 import b64encode
from importlib.resources import files

from .plot import label, number, scene, svg
from .raster import png
from .series import Series


def _pane(s, lang, mode, with_png):
    root = scene(s, lang)
    vector = svg(root)
    links = []
    targets = [("svg", "svg+xml", vector)]
    if with_png:
        targets.append(("png", "png", png(root)))
    for ext, mime, blob in targets:
        href = "data:image/" + mime + ";base64," + b64encode(blob).decode("ascii")
        filename = f"plot-{s.point}-T-{s.time_unit}-{lang}.{ext}"
        links.append(f'<a href="{href}" download="{filename}">↓ {ext.upper()}</a>')
    rows = "".join(
        f"<tr><td>{i + 1}</td><td>{number(t, 16)}</td><td>{number(v, 16)}</td></tr>"
        for i, (t, v) in enumerate(s.samples)
    )
    time = label(lang, "시간", "Time")
    title = label(lang, "입력 표본", "Input samples")
    unit = "°C"
    subtitle = label(lang, "단일 시계열", "Single series")
    return f"""<section class="{lang} {mode}" lang="{"en" if lang == "en" else "ko"}">
<div class="bar"><strong>{subtitle}</strong><nav>{" ".join(links)}</nav></div>
<div class="canvas">{vector.decode("utf-8")}</div>
<details><summary>{title} · {len(s.samples)}</summary>
<div class="scroll"><table><thead><tr><th>#</th><th>{time} ({s.time_unit})</th><th>T ({unit})</th></tr></thead>
<tbody>{rows}</tbody></table></div></details></section>"""


def page(series: Series, lang: str, alternate: bool, with_png: bool) -> bytes:
    """Generate only this series, with CSS language and unit controls and static downloads."""

    def option(group, key, title, checked):
        flag = " checked" if checked else ""
        return f'<input type="radio" name="{group}" id="{key}"{flag}><label for="{key}">{title}</label>'

    buttons = "".join(
        option("language", k, t, lang == k)
        for k, t in (("both", "한글 + EN"), ("ko", "한국어"), ("en", "English"))
    )
    buttons += option(
        "units", "standard", "s · °C", not alternate
    )
    buttons += option(
        "units", "alternate", "min · °C", alternate
    )
    panes = "".join(
        _pane(series.display(mode == "alternate"), language, mode, with_png)
        for mode in ("standard", "alternate")
        for language in ("both", "ko", "en")
    )
    css = files(__package__).joinpath("plot.css").read_text(encoding="utf-8")
    name = "FDPy"
    mark = files(__package__).joinpath(f"{name.lower()}.svg").read_text(encoding="utf8")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{name} Viewer · {series.point}</title><style>{css}</style></head>
<body><header><strong>{mark}{name} Viewer</strong><span>{series.point}　/　{series.component or "T"}</span></header>
<main>{buttons}{panes}</main></body></html>""".encode()
