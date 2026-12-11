#!/usr/bin/env python3
"""Convert line-art or multi-colour images into knitting, crochet, or cross-stitch charts."""

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


CRAFT_ASPECT_DEFAULTS = {
    "knit": 0.80,
    "single_crochet": 1.00,
    "cross_stitch": 1.00,
}

# Standard page dimensions in inches (rendered at 300 DPI)
PAGE_DIMENSIONS_IN: dict[str, tuple[float, float]] = {
    "a4": (8.27, 11.69),
    "a4-landscape": (11.69, 8.27),
    "letter": (8.50, 11.00),
    "letter-landscape": (11.00, 8.50),
}

# Standard CSS / W3C named colours (sRGB) for automatic swatch labelling
CSS_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "AliceBlue": (240, 248, 255),
    "AntiqueWhite": (250, 235, 215),
    "Aqua": (0, 255, 255),
    "Aquamarine": (127, 255, 212),
    "Azure": (240, 255, 255),
    "Beige": (245, 245, 220),
    "Bisque": (255, 228, 196),
    "Black": (0, 0, 0),
    "BlanchedAlmond": (255, 235, 205),
    "Blue": (0, 0, 255),
    "BlueViolet": (138, 43, 226),
    "Brown": (165, 42, 42),
    "BurlyWood": (222, 184, 135),
    "CadetBlue": (95, 158, 160),
    "Chartreuse": (127, 255, 0),
    "Chocolate": (210, 105, 30),
    "Coral": (255, 127, 80),
    "CornflowerBlue": (100, 149, 237),
    "Cornsilk": (255, 248, 220),
    "Crimson": (220, 20, 60),
    "Cyan": (0, 255, 255),
    "DarkBlue": (0, 0, 139),
    "DarkCyan": (0, 139, 139),
    "DarkGoldenRod": (184, 134, 11),
    "DarkGray": (169, 169, 169),
    "DarkGreen": (0, 100, 0),
    "DarkKhaki": (189, 183, 107),
    "DarkMagenta": (139, 0, 139),
    "DarkOliveGreen": (85, 107, 47),
    "DarkOrange": (255, 140, 0),
    "DarkOrchid": (153, 50, 204),
    "DarkRed": (139, 0, 0),
    "DarkSalmon": (233, 150, 122),
    "DarkSeaGreen": (143, 188, 143),
    "DarkSlateBlue": (72, 61, 139),
    "DarkSlateGray": (47, 79, 79),
    "DarkTurquoise": (0, 206, 209),
    "DarkViolet": (148, 0, 211),
    "DeepPink": (255, 20, 147),
    "DeepSkyBlue": (0, 191, 255),
    "DimGray": (105, 105, 105),
    "DodgerBlue": (30, 144, 255),
    "FireBrick": (178, 34, 34),
    "FloralWhite": (255, 250, 240),
    "ForestGreen": (34, 139, 34),
    "Fuchsia": (255, 0, 255),
    "Gainsboro": (220, 220, 220),
    "GhostWhite": (248, 248, 255),
    "Gold": (255, 215, 0),
    "GoldenRod": (218, 165, 32),
    "Gray": (128, 128, 128),
    "Green": (0, 128, 0),
    "GreenYellow": (173, 255, 47),
    "HoneyDew": (240, 255, 240),
    "HotPink": (255, 105, 180),
    "IndianRed": (205, 92, 92),
    "Indigo": (75, 0, 130),
    "Ivory": (255, 255, 240),
    "Khaki": (240, 230, 140),
    "Lavender": (230, 230, 250),
    "LavenderBlush": (255, 240, 245),
    "LawnGreen": (124, 252, 0),
    "LemonChiffon": (255, 250, 205),
    "LightBlue": (173, 216, 230),
    "LightCoral": (240, 128, 128),
    "LightCyan": (224, 255, 255),
    "LightGoldenRodYellow": (250, 250, 210),
    "LightGray": (211, 211, 211),
    "LightGreen": (144, 238, 144),
    "LightPink": (255, 182, 193),
    "LightSalmon": (255, 160, 122),
    "LightSeaGreen": (32, 178, 170),
    "LightSkyBlue": (135, 206, 250),
    "LightSlateGray": (119, 136, 153),
    "LightSteelBlue": (176, 196, 222),
    "LightYellow": (255, 255, 224),
    "Lime": (0, 255, 0),
    "LimeGreen": (50, 205, 50),
    "Linen": (250, 240, 230),
    "Magenta": (255, 0, 255),
    "Maroon": (128, 0, 0),
    "MediumAquaMarine": (102, 205, 170),
    "MediumBlue": (0, 0, 205),
    "MediumOrchid": (186, 85, 211),
    "MediumPurple": (147, 112, 219),
    "MediumSeaGreen": (60, 179, 113),
    "MediumSlateBlue": (123, 104, 238),
    "MediumSpringGreen": (0, 250, 154),
    "MediumTurquoise": (72, 209, 204),
    "MediumVioletRed": (199, 21, 133),
    "MidnightBlue": (25, 25, 112),
    "MintCream": (245, 255, 250),
    "MistyRose": (255, 228, 225),
    "Moccasin": (255, 228, 181),
    "NavajoWhite": (255, 222, 173),
    "Navy": (0, 0, 128),
    "OldLace": (253, 245, 230),
    "Olive": (128, 128, 0),
    "OliveDrab": (107, 142, 35),
    "Orange": (255, 165, 0),
    "OrangeRed": (255, 69, 0),
    "Orchid": (218, 112, 214),
    "PaleGoldenRod": (238, 232, 170),
    "PaleGreen": (152, 251, 152),
    "PaleTurquoise": (175, 238, 238),
    "PaleVioletRed": (219, 112, 147),
    "PapayaWhip": (255, 239, 213),
    "PeachPuff": (255, 218, 185),
    "Peru": (205, 133, 63),
    "Pink": (255, 192, 203),
    "Plum": (221, 160, 221),
    "PowderBlue": (176, 224, 230),
    "Purple": (128, 0, 128),
    "RebeccaPurple": (102, 51, 153),
    "Red": (255, 0, 0),
    "RosyBrown": (188, 143, 143),
    "RoyalBlue": (65, 105, 225),
    "SaddleBrown": (139, 69, 19),
    "Salmon": (250, 128, 114),
    "SandyBrown": (244, 164, 96),
    "SeaGreen": (46, 139, 87),
    "SeaShell": (255, 245, 238),
    "Sienna": (160, 82, 45),
    "Silver": (192, 192, 192),
    "SkyBlue": (135, 206, 235),
    "SlateBlue": (106, 90, 205),
    "SlateGray": (112, 128, 144),
    "Snow": (255, 250, 250),
    "SpringGreen": (0, 255, 127),
    "SteelBlue": (70, 130, 180),
    "Tan": (210, 180, 140),
    "Teal": (0, 128, 128),
    "Thistle": (216, 191, 216),
    "Tomato": (255, 99, 71),
    "Turquoise": (64, 224, 208),
    "Violet": (238, 130, 238),
    "Wheat": (245, 222, 179),
    "White": (255, 255, 255),
    "WhiteSmoke": (245, 245, 245),
    "Yellow": (255, 255, 0),
    "YellowGreen": (154, 205, 50),
}


def sq_dist(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> int:
    return (c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2


def nearest_css_color_name(rgb: tuple[int, int, int]) -> str:
    return min(CSS_NAMED_COLORS.items(), key=lambda item: sq_dist(rgb, item[1]))[0]


def format_swatch_label(
    idx: int,
    rgb: tuple[int, int, int],
    explicit_name: str | None,
    cnt: int,
    pct: float,
) -> str:
    name = explicit_name if explicit_name else nearest_css_color_name(rgb)
    rgb_str = f"({rgb[0]},{rgb[1]},{rgb[2]})"
    return f"[{idx}] {name} {rgb_str} {cnt} Stitches ({pct:.1f}%)"


def thicken_dark_lines(img: Image.Image, kernel_size: int) -> Image.Image:
    if kernel_size <= 1:
        return img
    if kernel_size % 2 == 0:
        raise ValueError(
            "--thicken-lines must be an odd integer greater than or equal to 3 (e.g. 3 or 5)."
        )
    return img.filter(ImageFilter.MinFilter(size=kernel_size))


def parse_rgb_token(token: str) -> tuple[int, int, int]:
    token = token.strip()
    if token.startswith("#"):
        hex_str = token[1:]
        if len(hex_str) == 3:
            hex_str = "".join(ch * 2 for ch in hex_str)
        if len(hex_str) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", hex_str):
            raise ValueError(f"Invalid hex colour: {token!r}")
        return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))

    parts = [p.strip() for p in token.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid RGB colour triple: {token!r}")
    vals = tuple(int(p) for p in parts)
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError(f"RGB values must be in 0..255: {token!r}")
    return vals


def parse_inline_palette(spec: str) -> tuple[list[tuple[int, int, int]], list[str | None]]:
    sep = ";" if ";" in spec else None
    if sep:
        raw_items = [item.strip() for item in spec.split(";") if item.strip()]
    else:
        if "#" in spec:
            raw_items = [item.strip() for item in spec.split(",") if item.strip()]
        else:
            raw_items = [spec.strip()] if spec.strip() else []

    if not raw_items:
        raise ValueError("Empty --palette specification.")

    rgbs = [parse_rgb_token(item) for item in raw_items]
    names = [None] * len(rgbs)
    return rgbs, names


def load_palette_json(json_path: str) -> tuple[list[tuple[int, int, int]], list[str | None]]:
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    entries = data["colors"] if isinstance(data, dict) and "colors" in data else data
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Palette JSON {json_path!r} must contain a non-empty 'colors' list.")

    rgbs: list[tuple[int, int, int]] = []
    names: list[str | None] = []

    for entry in entries:
        if isinstance(entry, str):
            rgbs.append(parse_rgb_token(entry))
            names.append(None)
        elif isinstance(entry, list):
            if len(entry) != 3:
                raise ValueError(f"Invalid RGB array in JSON: {entry!r}")
            rgbs.append((int(entry[0]), int(entry[1]), int(entry[2])))
            names.append(None)
        elif isinstance(entry, dict):
            name = entry.get("name")
            if "rgb" in entry:
                raw_rgb = entry["rgb"]
                if isinstance(raw_rgb, str):
                    rgb = parse_rgb_token(raw_rgb)
                elif isinstance(raw_rgb, list) and len(raw_rgb) == 3:
                    rgb = (int(raw_rgb[0]), int(raw_rgb[1]), int(raw_rgb[2]))
                else:
                    raise ValueError(f"Invalid 'rgb' field in JSON entry: {entry!r}")
            elif "hex" in entry:
                rgb = parse_rgb_token(str(entry["hex"]))
            else:
                raise ValueError(f"JSON colour entry missing 'rgb' or 'hex': {entry!r}")
            rgbs.append(rgb)
            names.append(str(name) if name else None)
        else:
            raise ValueError(f"Unsupported colour entry in JSON: {entry!r}")

    return rgbs, names


def extract_chroma_aware_palette(
    img: Image.Image, num_colors: int, mode: str
) -> tuple[list[tuple[int, int, int]], list[str | None]]:
    if mode == "bw":
        return [(255, 255, 255), (20, 20, 20)], ["White", "Black"]

    quantized = img.quantize(colors=max(num_colors * 4, 24), method=Image.Quantize.MEDIANCUT)
    raw_palette = quantized.getpalette() or []
    counts = Counter(quantized.getdata())

    candidates: list[tuple[int, tuple[int, int, int], float]] = []
    for idx, count in counts.most_common():
        base = idx * 3
        if base + 2 >= len(raw_palette):
            continue
        r, g, b = raw_palette[base], raw_palette[base + 1], raw_palette[base + 2]
        chroma = float(max(r, g, b) - min(r, g, b))
        candidates.append((count, (r, g, b), chroma))

    selected: list[tuple[int, int, int]] = []
    ranked = sorted(
        candidates,
        key=lambda item: item[0] * (1.0 + (item[2] / 128.0) ** 1.5),
        reverse=True,
    )

    for _count, rgb, _chroma in ranked:
        if all(sq_dist(rgb, existing) >= 1800 for existing in selected):
            selected.append(rgb)
        if len(selected) >= num_colors:
            break

    if not selected:
        selected = [(250, 250, 250), (32, 32, 32)]

    selected.sort(key=lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2], reverse=True)
    return selected, [None] * len(selected)


def map_pixels_to_palette(
    img: Image.Image, palette_rgb: list[tuple[int, int, int]]
) -> list[list[int]]:
    w, h = img.size
    pixels = list(img.getdata())
    cache: dict[tuple[int, int, int], int] = {}
    grid: list[list[int]] = []

    for y in range(h):
        row: list[int] = []
        row_offset = y * w
        for x in range(w):
            px = pixels[row_offset + x]
            idx = cache.get(px)
            if idx is None:
                idx = min(range(len(palette_rgb)), key=lambda i: sq_dist(px, palette_rgb[i]))
                cache[px] = idx
            row.append(idx)
        grid.append(row)
    return grid


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_swatch_circle(
    canvas: Image.Image,
    cx: int,
    cy: int,
    radius: int,
    fill_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int] = (75, 75, 75),
    outline_px: int = 2,
) -> None:
    """Draw a smooth 4x-supersampled circular yarn swatch centered at (cx, cy)."""
    scale = 4
    pad = 3
    size = (radius + pad) * 2
    hi_size = size * scale

    badge = Image.new("RGBA", (hi_size, hi_size), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(badge)

    inset = pad * scale
    bdraw.ellipse(
        [inset, inset, hi_size - inset - 1, hi_size - inset - 1],
        fill=(*fill_rgb, 255),
        outline=(*outline_rgb, 255),
        width=max(1, outline_px * scale),
    )

    badge = badge.resize((size, size), resample=Image.Resampling.LANCZOS)
    canvas.paste(badge, (cx - radius - pad, cy - radius - pad), badge)


def draw_chart_canvas(
    grid: list[list[int]],
    palette_rgb: list[tuple[int, int, int]],
    palette_names: list[str | None],
    counts: Counter,
    cell_w: int,
    cell_h: int,
    grid_every: int,
    show_thumbnail: bool,
    show_crosses: bool,
    fixed_canvas_size: tuple[int, int] | None = None,
    page_margins: tuple[int, int, int] | None = None,
    fixed_header_h: int | None = None,
) -> tuple[Image.Image, int]:
    rows = len(grid)
    cols = len(grid[0])
    total_stitches = rows * cols

    grid_w = cols * cell_w
    grid_h = rows * cell_h

    margin_x = max(72, int(cell_w * 2.8))
    margin_bottom = max(60, int(cell_h * 2.4))
    approx_canvas_w = margin_x * 2 + grid_w

    ref_w = fixed_canvas_size[0] if fixed_canvas_size else approx_canvas_w
    key_font_size = max(24, min(int(round(cell_w * 1.45)), int(round(ref_w * 0.022))))
    key_font = load_font(key_font_size, bold=True)

    axis_font = load_font(max(14, int(round(min(cell_w, cell_h) * 0.72))), bold=True)
    preview_font = load_font(max(14, int(round(min(cell_w, cell_h) * 0.68))), bold=True)

    dummy = Image.new("RGB", (10, 10))
    ddraw = ImageDraw.Draw(dummy)
    sample_bbox = ddraw.textbbox(
        (0, 0), "[0] LightSalmon (255,160,122) 9999 Stitches (100.0%)", font=key_font
    )
    text_h = sample_bbox[3] - sample_bbox[1]

    circle_radius = max(14, int(round(text_h * 0.88)))
    row_step = max(text_h, circle_radius * 2) + 12

    num_key_rows = len(palette_rgb)
    key_block_h = num_key_rows * row_step + 24

    if fixed_header_h is not None:
        header_h = fixed_header_h
    else:
        thumb_h_cap = max(140, int(grid_h * 0.20)) if fixed_canvas_size is None else max(110, key_block_h - 32)
        max_thumb_w = max(140, int(grid_w * 0.22))
        max_thumb_h = thumb_h_cap
        scale_t = min(max_thumb_w / max(1, grid_w), max_thumb_h / max(1, grid_h))
        thumb_w = max(40, int(round(grid_w * scale_t)))
        thumb_h = max(40, int(round(grid_h * scale_t)))
        thumb_box_h = thumb_h + 36
        header_h = max(key_block_h + 36, thumb_box_h + 36, 150)

    if show_thumbnail:
        max_thumb_w = max(140, int(grid_w * 0.22))
        max_thumb_h = max(90, header_h - 56) if fixed_canvas_size is not None else max(140, int(grid_h * 0.20))
        scale_t = min(max_thumb_w / max(1, grid_w), max_thumb_h / max(1, grid_h))
        thumb_w = max(40, int(round(grid_w * scale_t)))
        thumb_h = max(40, int(round(grid_h * scale_t)))
        thumb_box_w = thumb_w + 20
        thumb_box_h = thumb_h + 36
    else:
        thumb_w = 0
        thumb_h = 0
        thumb_box_w = 0
        thumb_box_h = 0

    if fixed_canvas_size is not None:
        canvas_w, canvas_h = fixed_canvas_size
        pad_x, pad_top, pad_bottom = page_margins if page_margins else (margin_x, 24, margin_bottom)
        gx0 = pad_x + max(0, (canvas_w - 2 * pad_x - grid_w) // 2)
        grid_area_top = pad_top + header_h
        avail_h = max(1, canvas_h - grid_area_top - pad_bottom)
        gy0 = grid_area_top + max(0, (avail_h - grid_h) // 2)
    else:
        canvas_w = approx_canvas_w
        canvas_h = header_h + grid_h + margin_bottom
        pad_x = margin_x
        pad_top = 0
        gx0 = margin_x
        gy0 = header_h

    bg_color = (242, 242, 242)
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    swatch_x = pad_x + 8
    text_x = swatch_x + (circle_radius * 2) + 18
    start_y = pad_top + 16

    for idx, rgb in enumerate(palette_rgb):
        cnt = counts.get(idx, 0)
        pct = (cnt / total_stitches * 100.0) if total_stitches else 0.0
        label = format_swatch_label(idx, rgb, palette_names[idx], cnt, pct)

        row_y = start_y + idx * row_step
        bbox = draw.textbbox((text_x, row_y), label, font=key_font)
        cy = int(round((bbox[1] + bbox[3]) / 2.0))
        cx = swatch_x + circle_radius

        draw_swatch_circle(
            canvas,
            cx=cx,
            cy=cy,
            radius=circle_radius,
            fill_rgb=rgb,
            outline_rgb=(75, 75, 75),
            outline_px=2,
        )
        draw.text((text_x, row_y), label, fill=(20, 20, 20), font=key_font)

    if show_thumbnail:
        thumb_src = Image.new("RGB", (cols, rows))
        thumb_src.putdata([palette_rgb[val] for r in grid for val in r])
        thumb_img = thumb_src.resize((thumb_w, thumb_h), resample=Image.Resampling.NEAREST)

        box_x1 = canvas_w - pad_x - thumb_box_w
        box_y1 = pad_top + 12
        box_x2 = canvas_w - pad_x
        box_y2 = box_y1 + thumb_box_h

        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=(255, 255, 255), outline=(215, 215, 215))
        pbbox = draw.textbbox((0, 0), "PREVIEW", font=preview_font)
        pw = pbbox[2] - pbbox[0]
        draw.text(
            (box_x1 + (thumb_box_w - pw) // 2, box_y1 + 6),
            "PREVIEW",
            fill=(60, 60, 60),
            font=preview_font,
        )
        canvas.paste(thumb_img, (box_x1 + 10, box_y1 + 28))

    for r_idx, row in enumerate(grid):
        y1 = gy0 + r_idx * cell_h
        y2 = y1 + cell_h
        for c_idx, val in enumerate(row):
            x1 = gx0 + c_idx * cell_w
            x2 = x1 + cell_w
            fill = palette_rgb[val]
            draw.rectangle([x1, y1, x2, y2], fill=fill)

            if show_crosses and val != 0:
                lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
                x_col = (235, 235, 235) if lum < 110 else (50, 50, 50)
                pad_x_c = max(2, cell_w // 5)
                pad_y_c = max(2, cell_h // 5)
                draw.line([x1 + pad_x_c, y1 + pad_y_c, x2 - pad_x_c, y2 - pad_y_c], fill=x_col, width=1)
                draw.line([x1 + pad_x_c, y2 - pad_y_c, x2 - pad_x_c, y1 + pad_y_c], fill=x_col, width=1)

    minor_col = (165, 165, 165)
    for c in range(cols + 1):
        x = gx0 + c * cell_w
        draw.line([x, gy0, x, gy0 + grid_h], fill=minor_col, width=1)
    for r in range(rows + 1):
        y = gy0 + r * cell_h
        draw.line([gx0, y, gx0 + grid_w, y], fill=minor_col, width=1)

    if grid_every > 0:
        for c in range(grid_every, cols + 1, grid_every):
            x = gx0 + c * cell_w
            major_col = (185, 35, 35) if (c // grid_every) % 2 == 1 else (30, 130, 55)
            draw.line([x, gy0, x, gy0 + grid_h], fill=major_col, width=2)

            lbl = str(c)
            lb = draw.textbbox((0, 0), lbl, font=axis_font)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]
            draw.text((x - lw // 2, gy0 - lh - 6), lbl, fill=major_col, font=axis_font)
            draw.text((x - lw // 2, gy0 + grid_h + 6), lbl, fill=major_col, font=axis_font)

        for r_num in range(grid_every, rows + 1, grid_every):
            y = gy0 + (rows - r_num) * cell_h
            major_col = (30, 130, 55) if (r_num // grid_every) % 2 == 1 else (185, 35, 35)
            draw.line([gx0, y, gx0 + grid_w, y], fill=major_col, width=2)

            lbl = str(r_num)
            lb = draw.textbbox((0, 0), lbl, font=axis_font)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]
            draw.text((gx0 - lw - 10, y - lh // 2), lbl, fill=major_col, font=axis_font)
            draw.text((gx0 + grid_w + 10, y - lh // 2), lbl, fill=major_col, font=axis_font)

    return canvas, num_key_rows


def resolve_pdf_page_size(pdf_size: str, cols: int, rows: int, aspect_ratio: float) -> str | None:
    if pdf_size == "none":
        return None
    if pdf_size == "auto":
        grid_w = cols
        grid_h = rows / aspect_ratio
        return "a4-landscape" if grid_w > grid_h * 1.15 else "a4"
    return pdf_size


def render_pdf_page(
    grid: list[list[int]],
    palette_rgb: list[tuple[int, int, int]],
    palette_names: list[str | None],
    counts: Counter,
    aspect_ratio: float,
    grid_every: int,
    show_thumbnail: bool,
    show_crosses: bool,
    page_key: str,
    out_pdf: str,
    dpi: int = 300,
) -> None:
    rows = len(grid)
    cols = len(grid[0])
    w_in, h_in = PAGE_DIMENSIONS_IN[page_key]
    page_w = int(round(w_in * dpi))
    page_h = int(round(h_in * dpi))

    pad_x = int(round(0.65 * dpi))
    pad_top = int(round(0.45 * dpi))
    pad_bottom = int(round(0.55 * dpi))

    key_font_size = max(24, int(round(page_w * 0.022)))
    key_font = load_font(key_font_size, bold=True)
    dummy = Image.new("RGB", (10, 10))
    ddraw = ImageDraw.Draw(dummy)
    sample_bbox = ddraw.textbbox(
        (0, 0), "[0] LightSalmon (255,160,122) 9999 Stitches (100.0%)", font=key_font
    )
    text_h = sample_bbox[3] - sample_bbox[1]
    circle_radius = max(14, int(round(text_h * 0.88)))
    row_step = max(text_h, circle_radius * 2) + 12
    header_h = max(160, len(palette_rgb) * row_step + 40)

    axis_pad_x = int(round(0.35 * dpi))
    axis_pad_y = int(round(0.35 * dpi))

    avail_w = max(200, page_w - 2 * (pad_x + axis_pad_x))
    avail_h = max(200, page_h - pad_top - header_h - pad_bottom - 2 * axis_pad_y)

    max_cell_w_by_width = avail_w / max(1, cols)
    max_cell_w_by_height = (avail_h * aspect_ratio) / max(1, rows)
    cell_w = max(4, int(min(max_cell_w_by_width, max_cell_w_by_height)))
    cell_h = max(4, int(round(cell_w / aspect_ratio)))

    page_canvas, _ = draw_chart_canvas(
        grid=grid,
        palette_rgb=palette_rgb,
        palette_names=palette_names,
        counts=counts,
        cell_w=cell_w,
        cell_h=cell_h,
        grid_every=grid_every,
        show_thumbnail=show_thumbnail,
        show_crosses=show_crosses,
        fixed_canvas_size=(page_w, page_h),
        page_margins=(pad_x + axis_pad_x, pad_top, pad_bottom + axis_pad_y),
        fixed_header_h=header_h,
    )
    page_canvas.save(out_pdf, format="PDF", resolution=float(dpi))


def write_pattern_outputs(
    grid: list[list[int]],
    palette_rgb: list[tuple[int, int, int]],
    palette_names: list[str | None],
    counts: Counter,
    named_stitches: bool,
    out_txt: str,
    out_csv: str,
) -> None:
    rows = len(grid)
    cols = len(grid[0])
    total = rows * cols

    resolved_names = [
        palette_names[i] if palette_names[i] else nearest_css_color_name(palette_rgb[i])
        for i in range(len(palette_rgb))
    ]

    legend_parts = []
    for idx, rgb in enumerate(palette_rgb):
        cnt = counts.get(idx, 0)
        pct = (cnt / total * 100.0) if total else 0.0
        label = resolved_names[idx]
        legend_parts.append(
            f"{idx}={label} ({rgb[0]},{rgb[1]},{rgb[2]}) ({cnt} Stitches, {pct:.1f}%)"
        )

    with open(out_txt, "w", encoding="utf-8") as fh:
        fh.write(f"Grid: {cols} stitches wide x {rows} rows high ({total} total stitches)\n")
        fh.write("Legend: " + " | ".join(legend_parts) + "\n")
        fh.write("-" * 72 + "\n")

        for row_num in range(1, rows + 1):
            row = grid[rows - row_num]
            is_rs = (row_num % 2 == 1)
            ordered = list(reversed(row)) if is_rs else list(row)
            side = "RS (R->L)" if is_rs else "WS (L->R)"

            runs: list[str] = []
            cur_val = ordered[0]
            cur_len = 1
            for val in ordered[1:]:
                if val == cur_val:
                    cur_len += 1
                else:
                    tok = resolved_names[cur_val] if named_stitches else str(cur_val)
                    runs.append(f"{cur_len}x {tok}")
                    cur_val = val
                    cur_len = 1
            tok = resolved_names[cur_val] if named_stitches else str(cur_val)
            runs.append(f"{cur_len}x {tok}")

            fh.write(f"Row {row_num:03d} [{side}]: {', '.join(runs)}\n")

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for row in grid:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert line-art or multi-colour images into knitting, crochet, or cross-stitch charts."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="image_dde174.jpg",
        help="Path to input image file (default: image_dde174.jpg)",
    )
    parser.add_argument(
        "-w",
        "--width",
        "--width-stitches",
        dest="width_stitches",
        type=int,
        default=80,
        help="Pattern width in stitches (default: 80)",
    )
    parser.add_argument(
        "-n",
        "--colors",
        "--num-colors",
        dest="num_colors",
        type=int,
        default=6,
        help="Maximum palette colours in palette mode (default: 6)",
    )
    parser.add_argument(
        "--palette",
        type=str,
        default=None,
        help="Custom inline palette as RGB triples or #RRGGBB hex codes (e.g. '250,250,250; 224,78,24' or '#FAFAFA,#E04E18')",
    )
    parser.add_argument(
        "--palette-json",
        type=str,
        default=None,
        help="Path to JSON file defining custom RGB/hex colours and optional shade names",
    )
    parser.add_argument(
        "--named-stitches",
        action="store_true",
        help="Use colour names (from --palette-json or nearest CSS colour) in .txt row instructions",
    )
    parser.add_argument(
        "--thicken-lines",
        type=int,
        default=1,
        help="Apply PIL MinFilter of odd size N (e.g. 3 or 5) to bold dark lines before resizing (default: 1 = off)",
    )
    parser.add_argument(
        "-c",
        "--craft",
        choices=["knit", "single_crochet", "cross_stitch"],
        default="knit",
        help="Craft mode: knit, single_crochet, or cross_stitch (default: knit)",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--out-jpg",
        dest="out_chart_jpg",
        type=str,
        default=None,
        help="Output chart JPG path (default: <input_stem>_detailed_swatch.jpg)",
    )
    parser.add_argument(
        "--pdf-size",
        choices=["a4", "a4-landscape", "letter", "letter-landscape", "auto", "none"],
        default="a4",
        help="PDF page size: a4 (default), a4-landscape, letter, letter-landscape, auto, or none",
    )
    parser.add_argument(
        "--out-pdf",
        type=str,
        default=None,
        help="Output PDF path (default: <jpg_stem>.pdf)",
    )
    parser.add_argument(
        "--mode",
        "--color-mode",
        dest="mode",
        choices=["palette", "bw"],
        default="palette",
        help="Colour mode: palette or bw (default: palette)",
    )
    parser.add_argument(
        "--aspect-ratio",
        dest="stitch_aspect_ratio",
        type=float,
        default=None,
        help="Override stitch aspect ratio (default: uses craft default, e.g. 0.80 for knit)",
    )
    parser.add_argument(
        "--cell-px",
        type=int,
        default=24,
        help="Base pixel width per stitch cell in the JPG chart (default: 24)",
    )
    parser.add_argument(
        "--grid-every",
        type=int,
        default=10,
        help="Draw major counting grid lines every N stitches/rows (default: 10)",
    )
    parser.add_argument(
        "--no-thumbnail",
        action="store_true",
        help="Disable the pattern preview thumbnail in the top-right corner",
    )
    parser.add_argument(
        "--no-crosses",
        action="store_true",
        help="Omit diagonal X marks inside individual stitch cells",
    )

    args = parser.parse_args()

    aspect_ratio = (
        args.stitch_aspect_ratio
        if args.stitch_aspect_ratio is not None
        else CRAFT_ASPECT_DEFAULTS[args.craft]
    )
    if aspect_ratio <= 0:
        raise ValueError("--aspect-ratio must be greater than 0.")

    in_path = Path(args.input_path)
    stem = in_path.stem
    out_jpg = args.out_chart_jpg or f"{stem}_detailed_swatch.jpg"
    out_pdf = args.out_pdf or str(Path(out_jpg).with_suffix(".pdf"))
    out_txt = f"{stem}_swatch_pattern.txt"
    out_csv = f"{stem}_swatch_grid.csv"

    with Image.open(in_path) as raw_img:
        rgb_img = raw_img.convert("RGB")
        if args.thicken_lines > 1:
            rgb_img = thicken_dark_lines(rgb_img, args.thicken_lines)
        src_w, src_h = rgb_img.size
        target_w = max(1, args.width_stitches)
        target_h = max(1, int(round((src_h / src_w) * target_w * aspect_ratio)))
        sampled = rgb_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)

    if args.palette_json:
        palette_rgb, palette_names = load_palette_json(args.palette_json)
    elif args.palette:
        palette_rgb, palette_names = parse_inline_palette(args.palette)
    else:
        palette_rgb, palette_names = extract_chroma_aware_palette(
            sampled, num_colors=max(2, args.num_colors), mode=args.mode
        )

    grid = map_pixels_to_palette(sampled, palette_rgb)
    counts = Counter(val for row in grid for val in row)

    cell_w = max(8, int(round(args.cell_px)))
    cell_h = max(8, int(round(args.cell_px / aspect_ratio)))
    jpg_canvas, num_key_rows = draw_chart_canvas(
        grid=grid,
        palette_rgb=palette_rgb,
        palette_names=palette_names,
        counts=counts,
        cell_w=cell_w,
        cell_h=cell_h,
        grid_every=args.grid_every,
        show_thumbnail=not args.no_thumbnail,
        show_crosses=not args.no_crosses,
        fixed_canvas_size=None,
    )
    jpg_canvas.save(out_jpg, format="JPEG", quality=95)

    resolved_pdf = resolve_pdf_page_size(args.pdf_size, target_w, target_h, aspect_ratio)
    pdf_info = "none"
    if resolved_pdf is not None:
        render_pdf_page(
            grid=grid,
            palette_rgb=palette_rgb,
            palette_names=palette_names,
            counts=counts,
            aspect_ratio=aspect_ratio,
            grid_every=args.grid_every,
            show_thumbnail=not args.no_thumbnail,
            show_crosses=not args.no_crosses,
            page_key=resolved_pdf,
            out_pdf=out_pdf,
            dpi=300,
        )
        pdf_info = f"{out_pdf} ({resolved_pdf})"

    write_pattern_outputs(
        grid=grid,
        palette_rgb=palette_rgb,
        palette_names=palette_names,
        counts=counts,
        named_stitches=args.named_stitches,
        out_txt=out_txt,
        out_csv=out_csv,
    )

    ordered_counts = {str(i): counts.get(i, 0) for i in range(len(palette_rgb))}
    print(
        f"Generated {target_w}x{target_h} [{args.craft}, {args.mode}, "
        f"{len(palette_rgb)} cols, {num_key_rows} key rows] -> {out_jpg}, pdf={pdf_info}, {out_txt}, {out_csv}"
    )
    print(f"Palette RGB: {palette_rgb}")
    print(f"Stitch counts: {ordered_counts}")


if __name__ == "__main__":
    main()
