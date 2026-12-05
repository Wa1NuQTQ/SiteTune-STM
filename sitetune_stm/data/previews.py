"""Render portable curve and scan previews from archived measurements."""
from __future__ import annotations

from uuid import uuid4
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw
# Keep application reads independent of optional AI libraries' later PIL patches.
from PIL.Image import open as open_image
from PIL.PngImagePlugin import PngInfo

from sitetune_stm.science.iv_review import jump_marker_position
from sitetune_stm.science.leveling import HEIGHT_DISPLAY_STYLE, height_display_levels, subtract_plane


_SVG_HEADER = ('<svg xmlns="http://www.w3.org/2000/svg" data-iv-preview-version="2" '
               'width="900" height="560" viewBox="0 0 900 560">')


def current_curve_preview(path):
    header = _SVG_HEADER.encode("ascii")
    try:
        with path.open("rb") as stream:
            return stream.read(len(header)) == header
    except FileNotFoundError:
        return False


def curve_svg(record):
    if record.config is None:
        return (_SVG_HEADER + '<title>Archived I–V plot</title>'
                '<image href="source-iv.png" width="900" height="560" preserveAspectRatio="xMidYMid meet"/></svg>')
    series = (("Live", record.live_points, "#70a9b2"),
              ("Integrated", record.points, "#1676a5"))
    points = [point for _, values, _ in series for point in values]
    marker = jump_marker_position(record)
    currents_a = [point.mean_current_a for point in points]
    if marker is not None:
        currents_a.append(marker[1])
    scale, unit = (1e9, "nA") if any(abs(value) >= 1e-9 for value in currents_a) else (1e12, "pA")
    currents = [value * scale for value in currents_a]
    lo, hi = (min(currents), max(currents)) if currents else (0.0, 1.0)
    padding = max((hi - lo) * .08, max(abs(lo), abs(hi)) * .01, .001)
    lo, hi = lo - padding, hi + padding
    vmin, vmax = record.config.v_min, record.config.v_max

    def xy(voltage, current):
        return (90 + (voltage-vmin)/(vmax-vmin)*740,
                480 - (current*scale-lo)/(hi-lo)*400)

    out = [_SVG_HEADER,
           '<rect width="900" height="560" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#202b34">',
           '<text x="90" y="28" font-size="20">I–V</text>',
           f'<text x="90" y="52">{escape(record.stop_reason or record.status.value)} | '
           f'{len(record.points)} integrated / {len(record.live_points)} live points</text>']
    for i in range(6):
        x, y = 90 + i*148, 480 - i*80
        out += [f'<path d="M{x},80 V480 M90,{y} H830" stroke="#dfe5e8" fill="none"/>',
                f'<text x="{x}" y="505" text-anchor="middle">{vmin+(vmax-vmin)*i/5:.5g}</text>',
                f'<text x="80" y="{y+5}" text-anchor="end">{lo+(hi-lo)*i/5:.5g}</text>']
    out += ['<path d="M90,80 V480 H830" stroke="#202b34" fill="none"/>',
            '<text x="460" y="540" text-anchor="middle">Bias (V)</text>',
            f'<text x="24" y="280" transform="rotate(-90 24 280)" text-anchor="middle">Current ({unit})</text>']
    for index, (name, values, color) in enumerate(series):
        if not values:
            continue
        coordinates = [xy(point.voltage_v, point.mean_current_a) for point in values]
        line = " ".join(f"{x:.2f},{y:.2f}" for x,y in coordinates)
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x,y in coordinates:
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"/>')
        out.append(f'<text x="{570+index*140}" y="28" fill="{color}">{name}</text>')
    if marker is not None:
        x, y = xy(*marker)
        # Draw from inside the plot and leave the measured point uncovered.
        dx = 1 if x < 460 else -1
        dy = 1 if y < 280 else -1
        out.append(f'<g transform="translate({x:.2f} {y:.2f}) scale({dx} {dy})">'
                   '<path d="M16 16 L3 3 M4 10 L3 3 L10 4" fill="none" '
                   'stroke="#b45309" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
                   '</g>')
    elif record.candidate_voltage_v is not None:
        out.append(f'<text x="570" y="52">Jump at {record.candidate_voltage_v:.5g} V</text>')
    if not points:
        out.append('<text x="460" y="280" text-anchor="middle">No acquired points</text>')
    return "\n".join((*out, '</g></svg>'))


def current_scan_preview(path):
    if not path.is_file():
        return False
    try:
        with open_image(path) as image:
            return image.info.get("restolo_display_style") == HEIGHT_DISPLAY_STYLE
    except (OSError, ValueError):
        return False

def write_scan_preview(path, values, role, scan_id, point, changes=(), *, iv_id=None, scan_label=None):
    values = subtract_plane(values)
    finite = np.isfinite(values)
    gray = np.zeros(values.shape, dtype=np.uint8)
    if finite.any():
        lo, hi = height_display_levels(values)
        if hi > lo:
            gray[finite] = np.round(np.clip((values[finite] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    source = Image.fromarray(gray, "L").convert("RGB")
    extent = max(source.size)
    scale = min(1024 / extent, max(1, 480 / extent))
    preview_width, height = max(1, round(source.width * scale)), max(1, round(source.height * scale))
    width = max(480, preview_width)
    offset = (width - preview_width) // 2
    image = Image.new("RGB", (width, height + 74), "#101820")
    image.paste(source.resize((preview_width, height), Image.Resampling.NEAREST), (offset, 58))
    draw = ImageDraw.Draw(image)
    title = {"Precheck": "Target check 2/2", "Fifth": "Before pass 5/6",
             "Sixth": "Before pass 6/6", "After": "Post review 1/1"}.get(role, role)
    draw.text((8, 5), f"{title} | Scan {scan_label or scan_id}", fill="white")
    draw.text((8, 21), f"IV-{iv_id}" if iv_id else "Shared overview; target links: daily index / record JSON", fill="white")
    draw.text((8, 37), "Z robust plane | 1-99% gray | raw values: Zarr", fill="white")
    h, w = values.shape
    def xy(u, v):
        return offset + u / max(w - 1, 1) * (preview_width - 1), 58 + v / max(h - 1, 1) * (height - 1)
    for box in changes:
        x0, y0 = xy(box.x, box.y)
        x1, y1 = xy(box.x + box.width, box.y + box.height)
        draw.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), outline="#ffb000", width=2)
    if point is not None:
        x, y = xy(*point)
        draw.ellipse((x-7, y-7, x+7, y+7), outline="white", width=3)
        draw.line((x-11, y, x+11, y), fill="#ff3030", width=2)
        draw.line((x, y-11, x, y+11), fill="#ff3030", width=2)
    draw.text((8, height + 60), "Red cross: commanded tip point" if point is not None else "No command-point marker", fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        metadata = PngInfo()
        metadata.add_text("restolo_display_style", HEIGHT_DISPLAY_STYLE)
        metadata.add_text("restolo_scan_role", title)
        metadata.add_text("restolo_scan_id", scan_id)
        image.save(temporary, format="PNG", pnginfo=metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
