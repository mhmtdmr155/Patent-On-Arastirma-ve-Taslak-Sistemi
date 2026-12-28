"""Academic Chart Generator for PAT-0800-D01-R01 (Pillow PNG + Pure-Python SVG).

matplotlib/seaborn are not installed in `.venv`; reuses the project's clean Pillow + SVG
vector style to render crisp publication-ready charts with explicit titles, units, and legends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def _get_font(size: int = 14) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def save_grouped_bar_chart(
    *,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: dict[str, Sequence[float]],
    colors: Sequence[str],
    y_label: str,
    y_max: float,
    out_png: Path,
    out_svg: Path,
    value_fmt: str = "{:.2f}",
    width: int = 1040,
    height: int = 560,
) -> None:
    """Render clean grouped bar chart simultaneously as PNG (Pillow) and crisp SVG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    pad_l, pad_r, pad_t, pad_b = 88, 36, 98, 96
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n_cat = max(1, len(categories))
    s_names = list(series.keys())
    n_ser = max(1, len(s_names))
    y_max_eff = max(float(y_max), 1e-6)

    # PNG
    img = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(img)
    f_title = _get_font(22)
    f_sub = _get_font(13)
    f_lbl = _get_font(12)
    f_val = _get_font(11)

    draw.text((pad_l, 20), title, fill="#111827", font=f_title)
    draw.text((pad_l, 50), subtitle, fill="#4b5563", font=f_sub)

    # Legend
    lx = pad_l
    ly = 74
    for si, sname in enumerate(s_names):
        col = colors[si % len(colors)]
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=col)
        draw.text((lx + 20, ly - 1), sname, fill="#1f2937", font=f_lbl)
        lx += 20 + len(sname) * 8 + 26

    # Grid & Y axis
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="38" font-size="20" font-weight="600" fill="#111827">{title}</text>',
        f'<text x="{pad_l}" y="60" font-size="12" fill="#4b5563">{subtitle}</text>',
    ]
    slx = pad_l
    for si, sname in enumerate(s_names):
        col = colors[si % len(colors)]
        svg_lines.append(f'<rect x="{slx}" y="74" width="12" height="12" fill="{col}"/>')
        svg_lines.append(f'<text x="{slx + 18}" y="84" font-size="12" fill="#1f2937">{sname}</text>')
        slx += 18 + len(sname) * 7 + 26

    for gi in range(6):
        frac = gi / 5.0
        yv = y_max_eff * frac
        yy = pad_t + plot_h - frac * plot_h
        draw.line([(pad_l, yy), (width - pad_r, yy)], fill="#e5e7eb", width=1)
        draw.text((16, yy - 7), value_fmt.format(yv), fill="#4b5563", font=f_lbl)
        svg_lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg_lines.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="#4b5563">{value_fmt.format(yv)}</text>')

    # Axes
    draw.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill="#374151", width=2)
    draw.line([(pad_l, pad_t + plot_h), (width - pad_r, pad_t + plot_h)], fill="#374151", width=2)
    svg_lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="2"/>')
    svg_lines.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="2"/>')
    svg_lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" font-size="12" fill="#374151" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})" text-anchor="middle">{y_label}</text>')

    group_w = plot_w / n_cat
    inner_w = group_w * 0.72
    bar_w = max(8.0, inner_w / n_ser - 4.0)

    for ci, cat in enumerate(categories):
        gx0 = pad_l + ci * group_w + (group_w - inner_w) / 2.0
        for si, sname in enumerate(s_names):
            vals = series[sname]
            val = float(vals[ci]) if ci < len(vals) else 0.0
            frac = max(0.0, min(1.0, val / y_max_eff))
            bh = frac * plot_h
            bx0 = gx0 + si * (bar_w + 4.0)
            bx1 = bx0 + bar_w
            by0 = pad_t + plot_h - bh
            by1 = pad_t + plot_h
            col = colors[si % len(colors)]
            draw.rectangle([bx0, by0, bx1, by1], fill=col)
            txt = value_fmt.format(val)
            draw.text((bx0 + 1, max(pad_t - 14, by0 - 15)), txt, fill="#111827", font=f_val)
            svg_lines.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}"/>')
            svg_lines.append(f'<text x="{(bx0 + bx1) / 2:.1f}" y="{max(pad_t - 6, by0 - 5):.1f}" font-size="10" text-anchor="middle" fill="#111827">{txt}</text>')

        cx = pad_l + ci * group_w + group_w / 2.0
        draw.text((cx - len(cat) * 3.2, pad_t + plot_h + 14), cat, fill="#111827", font=f_lbl)
        svg_lines.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 22}" font-size="11" text-anchor="middle" fill="#111827">{cat}</text>')

    draw.text((pad_l, height - 28), f"Y-Axis: {y_label}", fill="#6b7280", font=f_val)
    svg_lines.append("</svg>")
    img.save(out_png)
    out_svg.write_text("\n".join(svg_lines), encoding="utf-8")
