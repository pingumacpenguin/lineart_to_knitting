#!/usr/bin/env python3
"""
lineart_to_knitting.py

Convert line-art or full-colour illustrations into knitting, single-crochet,
or cross-stitch charts, printable PDFs, pattern text instructions, CSV grids,
and (for knitting) visual row-by-row stockinette stitch group guides.
"""

import argparse
import csv
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont


# ---------------------------------------------------------------------------
# Aspect ratios (width / height of a single stitch)
# ---------------------------------------------------------------------------
STITCH_ASPECT = {
    "knit": 0.78,            # Standard stockinette stitch is wider than tall (~4:5)
    "single_crochet": 0.92,  # Single crochet is nearly square
    "cross_stitch": 1.00,    # Aida / evenweave cross stitch is square
}

PAGE_SIZES_INCHES = {
    "a4": (8.27, 11.69),
    "letter": (8.50, 11.00),
}


# ---------------------------------------------------------------------------
# Colour naming & two-letter abbreviation helpers
# ---------------------------------------------------------------------------
def closest_css_colour_name(rgb: Tuple[int, int, int]) -> str:
    best_name = "Custom"
    best_dist = float("inf")
    r0, g0, b0 = rgb
    for name, hex_val in ImageColor.colormap.items():
        if name.startswith("grey") or name.startswith("gray"):
            if name not in ("gray", "darkgray", "lightgray", "dimgray"):
                continue
        r1, g1, b1 = ImageColor.getrgb(hex_val)
        dist = (r0 - r1) ** 2 + (g0 - g1) ** 2 + (b0 - b1) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    # Split camel/concatenated CSS names cleanly where obvious, else title-case
    return best_name.capitalize()


def make_two_letter_codes(
    names: Sequence[str], explicit_codes: Optional[Sequence[Optional[str]]] = None
) -> List[str]:
    used = set()
    codes: List[str] = []
    for idx, name in enumerate(names):
        if explicit_codes and idx < len(explicit_codes) and explicit_codes[idx]:
            cand = re.sub(r"[^A-Za-z0-9]", "", explicit_codes[idx]).upper()[:2]
            if len(cand) == 2 and cand not in used:
                used.add(cand)
                codes.append(cand)
                continue

        clean = re.sub(r"[^A-Za-z0-9\s-]", "", name).strip()
        words = [w for w in clean.replace("-", " ").split() if w]
        cands: List[str] = []
        if len(words) >= 2:
            cands.append((words[0][0] + words[1][0]).upper())
            if len(words[1]) > 1:
                cands.append((words[0][0] + words[1][1]).upper())
            if len(words[0]) > 1:
                cands.append((words[0][1] + words[1][0]).upper())
        letters_only = re.sub(r"[^A-Za-z]", "", clean).upper()
        if len(letters_only) >= 2:
            cands.append(letters_only[:2])
            for ch in letters_only[2:]:
                cands.append(letters_only[0] + ch)

        chosen = None
        for c in cands:
            if len(c) == 2 and c not in used:
                chosen = c
                break

        if chosen is None:
            for a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    cand = a + b
                    if cand not in used:
                        chosen = cand
                        break
                if chosen:
                    break

        used.add(chosen)
        codes.append(chosen)
    return codes


# ---------------------------------------------------------------------------
# Font loading
# ---------------------------------------------------------------------------
def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=max(8, size))
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Image preprocessing & quantization
# ---------------------------------------------------------------------------
def load_palette_json(json_path: str) -> Tuple[List[Tuple[int, int, int]], List[str], List[Optional[str]]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = data["colors"] if isinstance(data, dict) and "colors" in data else data
    rgbs: List[Tuple[int, int, int]] = []
    names: List[str] = []
    codes: List[Optional[str]] = []

    for idx, item in enumerate(entries):
        rgb = tuple(int(c) for c in item["rgb"][:3])
        name = item.get("name") or closest_css_colour_name(rgb)
        code = item.get("code")
        rgbs.append(rgb)
        names.append(name)
        codes.append(code)

    return rgbs, names, codes


def rgb_to_lab_array(rgb_arr: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array (..., 3) to perceptual CIE Lab float32 array."""
    arr = rgb_arr.astype(np.float32) / 255.0
    mask = arr > 0.04045
    linear = np.where(mask, ((arr + 0.055) / 1.055) ** 2.4, arr / 12.92)

    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # D65 reference white
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)
    return np.stack([L, a, b_val], axis=-1)


def prepare_stitch_grid(
    image_path: str,
    width_stitches: int,
    stitch_type: str = "knit",
    mode: str = "auto",
    num_colors: int = 2,
    palette_json: Optional[str] = None,
    thicken_lines: int = 0,
    threshold: int = 180,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]], List[str], List[str], str]:
    img = Image.open(image_path).convert("RGBA")
    # Composite alpha onto pure white background
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")

    if thicken_lines > 0:
        # MinFilter dilates dark lines on light backgrounds
        k = 2 * thicken_lines + 1
        img = img.filter(ImageFilter.MinFilter(size=k))

    aspect = STITCH_ASPECT.get(stitch_type, 0.78)
    orig_w, orig_h = img.size
    height_stitches = max(1, int(round((orig_h / orig_w) * width_stitches * aspect)))

    # Decide mode automatically if requested
    effective_mode = mode
    if mode == "auto":
        if palette_json:
            effective_mode = "palette"
        else:
            small_probe = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
            sat = np.max(small_probe, axis=-1) - np.min(small_probe, axis=-1)
            if np.mean(sat > 35) > 0.08 or num_colors > 2:
                effective_mode = "palette"
            else:
                effective_mode = "lineart"

    if effective_mode == "lineart":
        gray = img.convert("L").resize((width_stitches, height_stitches), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.uint8)
        grid = (arr < threshold).astype(np.int32)
        palette_rgb = [(255, 255, 255), (20, 20, 20)]
        palette_names = ["White", "Black"]
        palette_codes = make_two_letter_codes(palette_names)
        return grid, palette_rgb, palette_names, palette_codes, effective_mode

    # Multi-colour / palette quantization
    resized = img.resize((width_stitches, height_stitches), Image.Resampling.LANCZOS)
    arr_rgb = np.asarray(resized, dtype=np.uint8)

    if palette_json:
        palette_rgb, palette_names, explicit_codes = load_palette_json(palette_json)
        palette_codes = make_two_letter_codes(palette_names, explicit_codes)
        img_lab = rgb_to_lab_array(arr_rgb)
        pal_lab = rgb_to_lab_array(np.asarray(palette_rgb, dtype=np.uint8))
        diff = img_lab[:, :, None, :] - pal_lab[None, None, :, :]
        dist2 = np.sum(diff ** 2, axis=-1)
        grid = np.argmin(dist2, axis=-1).astype(np.int32)
        return grid, palette_rgb, palette_names, palette_codes, effective_mode

    # Automatic median-cut quantization to `num_colors`
    quant = resized.quantize(colors=max(2, num_colors), method=Image.Quantize.MEDIANCUT)
    raw_pal = quant.getpalette()[: max(2, num_colors) * 3]
    pal_list = [
        (raw_pal[i], raw_pal[i + 1], raw_pal[i + 2])
        for i in range(0, len(raw_pal), 3)
    ]
    q_arr = np.asarray(quant, dtype=np.int32)

    # Sort palette so lightest / background colour is index 0
    order = sorted(
        range(len(pal_list)),
        key=lambda i: -(0.299 * pal_list[i][0] + 0.587 * pal_list[i][1] + 0.114 * pal_list[i][2]),
    )
    remap = {old_i: new_i for new_i, old_i in enumerate(order)}
    grid = np.vectorize(remap.get)(q_arr).astype(np.int32)
    palette_rgb = [pal_list[i] for i in order]
    palette_names = [closest_css_colour_name(rgb) for rgb in palette_rgb]
    # Disambiguate duplicate CSS names if any
    seen_names: Dict[str, int] = {}
    unique_names: List[str] = []
    for n in palette_names:
        seen_names[n] = seen_names.get(n, 0) + 1
        unique_names.append(n if seen_names[n] == 1 else f"{n} {seen_names[n]}")
    palette_names = unique_names
    palette_codes = make_two_letter_codes(palette_names)
    return grid, palette_rgb, palette_names, palette_codes, effective_mode


# ---------------------------------------------------------------------------
# Run-length encoding helpers for pattern rows
# ---------------------------------------------------------------------------
def extract_row_runs(
    grid: np.ndarray,
    row_num: int,
    stitch_type: str = "knit",
    in_the_round: bool = False,
) -> Tuple[str, str, List[Tuple[int, int]]]:
    """
    Returns (direction_header, stitch_letter, runs) for 1-based bottom-up `row_num`.
    For knitting:
      - Odd rows are RS (Right Side, worked Right-to-Left) and Knit ('K').
      - Even rows are WS (Wrong Side, worked Left-to-Right) and Purl ('p'),
        unless working in the round (all RS Knit 'K').
    """
    total_rows = grid.shape[0]
    row = grid[total_rows - row_num].tolist()
    is_odd = (row_num % 2 == 1)

    if stitch_type == "knit":
        if in_the_round or is_odd:
            ordered = list(reversed(row))
            direction = "RS (R->L) Knit"
            stitch_char = "K"
        else:
            ordered = list(row)
            direction = "WS (L->R) Purl"
            stitch_char = "p"
    else:
        if in_the_round or is_odd:
            ordered = list(reversed(row))
            direction = "RS (R->L)"
            stitch_char = "sc" if stitch_type == "single_crochet" else "X"
        else:
            ordered = list(row)
            direction = "WS (L->R)"
            stitch_char = "sc" if stitch_type == "single_crochet" else "X"

    runs: List[Tuple[int, int]] = []
    cur_val = ordered[0]
    cur_len = 1
    for val in ordered[1:]:
        if val == cur_val:
            cur_len += 1
        else:
            runs.append((cur_val, cur_len))
            cur_val = val
            cur_len = 1
    runs.append((cur_val, cur_len))
    return direction, stitch_char, runs


# ---------------------------------------------------------------------------
# Export CSV & TXT pattern instructions
# ---------------------------------------------------------------------------
def save_csv_grid(grid: np.ndarray, out_csv: str) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in grid.tolist():
            writer.writerow(row)


def save_txt_pattern(
    grid: np.ndarray,
    palette_rgb: Sequence[Tuple[int, int, int]],
    palette_names: Sequence[str],
    palette_codes: Sequence[str],
    out_txt: str,
    stitch_type: str = "knit",
    named_stitches: bool = True,
    in_the_round: bool = False,
) -> Dict[str, int]:
    rows, cols = grid.shape
    total_stitches = rows * cols
    counts = {str(i): int(np.sum(grid == i)) for i in range(len(palette_rgb))}

    legend_parts = []
    for i, (rgb, name, code) in enumerate(zip(palette_rgb, palette_names, palette_codes)):
        cnt = counts[str(i)]
        pct = 100.0 * cnt / max(1, total_stitches)
        legend_parts.append(
            f"{i}={name} [{code}] ({rgb[0]},{rgb[1]},{rgb[2]}) ({cnt} Stitches, {pct:.1f}%)"
        )

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Grid: {cols} stitches wide x {rows} rows high ({total_stitches} total stitches)\n")
        f.write("Legend: " + " | ".join(legend_parts) + "\n")
        f.write("-" * 72 + "\n")

        for r_num in range(1, rows + 1):
            direction, stitch_char, runs = extract_row_runs(
                grid, r_num, stitch_type=stitch_type, in_the_round=in_the_round
            )
            parts = []
            for val, cnt in runs:
                if stitch_type == "knit":
                    if named_stitches:
                        parts.append(f"{cnt}x {palette_names[val]} ({palette_codes[val]}:{stitch_char})")
                    else:
                        parts.append(f"{palette_codes[val]}:{stitch_char} {cnt}")
                else:
                    lbl = palette_names[val] if named_stitches else f"C{val}"
                    parts.append(f"{cnt}x {lbl}")
            f.write(f"Row {r_num:03d} [{direction}]: " + ", ".join(parts) + "\n")

    return counts


# ---------------------------------------------------------------------------
# Detailed Swatch Chart Renderer (JPG + Printable PDF)
# ---------------------------------------------------------------------------
def render_swatch_chart(
    grid: np.ndarray,
    palette_rgb: Sequence[Tuple[int, int, int]],
    palette_names: Sequence[str],
    out_jpg: str,
    out_pdf: Optional[str] = None,
    stitch_type: str = "knit",
    no_crosses: bool = False,
    page_size: str = "a4",
    orientation: str = "auto",
) -> None:
    rows, cols = grid.shape
    total_stitches = rows * cols
    aspect = STITCH_ASPECT.get(stitch_type, 0.78)

    # Cell pixel dimensions for crisp high-res chart
    cell_h = 24
    cell_w = max(14, int(round(cell_h * aspect)))
    grid_w = cols * cell_w
    grid_h = rows * cell_h

    margin_x = 76
    margin_bottom = 64

    key_font = load_font(22, bold=True)
    axis_font = load_font(14, bold=True)
    preview_font = load_font(14, bold=True)

    # Dynamic legend height so swatches & preview box never clip
    line_h = 38
    legend_rows = len(palette_rgb)
    preview_box_w = max(140, min(240, int(round(grid_w * 0.18))))
    preview_box_h = max(120, int(round(preview_box_w * (grid_h / max(1, grid_w)))))
    header_h = max(legend_rows * line_h + 44, preview_box_h + 52)

    canvas_w = grid_w + margin_x * 2
    canvas_h = header_h + grid_h + margin_bottom
    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 242, 242))
    draw = ImageDraw.Draw(canvas)

    # Draw legend swatches on top-left
    lx = 36
    ly = 24
    radius = 12
    for idx, (rgb, name) in enumerate(zip(palette_rgb, palette_names)):
        cnt = int(np.sum(grid == idx))
        pct = 100.0 * cnt / max(1, total_stitches)
        cy = ly + idx * line_h + radius
        draw.ellipse(
            [lx, cy - radius, lx + radius * 2, cy + radius],
            fill=rgb,
            outline=(50, 50, 50),
            width=2,
        )
        txt = f"[{idx}] {name} ({rgb[0]},{rgb[1]},{rgb[2]}) {cnt} Stitches ({pct:.1f}%)"
        bb = draw.textbbox((0, 0), txt, font=key_font)
        ty = cy - (bb[1] + bb[3]) // 2
        draw.text((lx + radius * 2 + 12, ty), txt, fill=(20, 20, 20), font=key_font)

    # Draw mini preview in top-right
    px2 = canvas_w - 36
    px1 = px2 - preview_box_w
    py1 = 28
    py2 = py1 + preview_box_h
    draw.rectangle([px1 - 6, py1 - 24, px2 + 6, py2 + 6], fill=(255, 255, 255), outline=(180, 180, 180), width=1)
    p_lbl = "PREVIEW"
    pbb = draw.textbbox((0, 0), p_lbl, font=preview_font)
    draw.text(((px1 + px2) // 2 - (pbb[2] - pbb[0]) // 2, py1 - 20), p_lbl, fill=(40, 40, 40), font=preview_font)

    mini_arr = np.zeros((rows, cols, 3), dtype=np.uint8)
    for idx, rgb in enumerate(palette_rgb):
        mini_arr[grid == idx] = rgb
    mini_img = Image.fromarray(mini_arr, mode="RGB").resize((preview_box_w, preview_box_h), Image.Resampling.NEAREST)
    canvas.paste(mini_img, (px1, py1))

    # Draw stitch grid cells
    gx0 = margin_x
    gy0 = header_h
    for r in range(rows):
        y1 = gy0 + r * cell_h
        y2 = y1 + cell_h
        for c in range(cols):
            x1 = gx0 + c * cell_w
            x2 = x1 + cell_w
            val = int(grid[r, c])
            rgb = palette_rgb[val]
            draw.rectangle([x1, y1, x2, y2], fill=rgb)

            if stitch_type == "cross_stitch" and not no_crosses and val > 0:
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                x_col = (240, 240, 240) if lum < 120 else (30, 30, 30)
                draw.line([(x1 + 3, y1 + 3), (x2 - 3, y2 - 3)], fill=x_col, width=2)
                draw.line([(x1 + 3, y2 - 3), (x2 - 3, y1 + 3)], fill=x_col, width=2)

    # Grid lines & major 10-stitch markers
    for c in range(cols + 1):
        x = gx0 + c * cell_w
        if c % 10 == 0:
            col = (165, 35, 35) if (c // 10) % 2 == 1 else (35, 115, 55)
            w_line = 2
        else:
            col = (185, 185, 185)
            w_line = 1
        draw.line([(x, gy0), (x, gy0 + grid_h)], fill=col, width=w_line)

    for r in range(rows + 1):
        y = gy0 + r * cell_h
        row_from_bottom = rows - r
        if row_from_bottom % 10 == 0:
            col = (165, 35, 35) if (row_from_bottom // 10) % 2 == 1 else (35, 115, 55)
            w_line = 2
        else:
            col = (185, 185, 185)
            w_line = 1
        draw.line([(gx0, y), (gx0 + grid_w, y)], fill=col, width=w_line)

    # Axis numbers every 10 stitches
    for c in range(10, cols + 1, 10):
        x = gx0 + c * cell_w
        col = (165, 35, 35) if (c // 10) % 2 == 1 else (35, 115, 55)
        lbl = str(c)
        bb = draw.textbbox((0, 0), lbl, font=axis_font)
        tw = bb[2] - bb[0]
        draw.text((x - tw // 2, gy0 - 22), lbl, fill=col, font=axis_font)
        draw.text((x - tw // 2, gy0 + grid_h + 8), lbl, fill=col, font=axis_font)

    for row_num in range(10, rows + 1, 10):
        r = rows - row_num
        y = gy0 + r * cell_h
        col = (165, 35, 35) if (row_num // 10) % 2 == 1 else (35, 115, 55)
        lbl = str(row_num)
        bb = draw.textbbox((0, 0), lbl, font=axis_font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        draw.text((gx0 - tw - 10, y - th // 2), lbl, fill=col, font=axis_font)
        draw.text((gx0 + grid_w + 10, y - th // 2), lbl, fill=col, font=axis_font)

    canvas.save(out_jpg, quality=95)

    if out_pdf:
        dpi = 300
        pw_in, ph_in = PAGE_SIZES_INCHES.get(page_size.lower(), PAGE_SIZES_INCHES["a4"])
        eff_orient = orientation.lower()
        if eff_orient == "auto":
            eff_orient = "landscape" if canvas_w > canvas_h else "portrait"
        if eff_orient == "landscape":
            pw_in, ph_in = ph_in, pw_in

        page_w = int(round(pw_in * dpi))
        page_h = int(round(ph_in * dpi))
        pad = int(round(0.45 * dpi))

        avail_w = page_w - pad * 2
        avail_h = page_h - pad * 2
        scale = min(avail_w / canvas_w, avail_h / canvas_h)
        new_w = max(1, int(round(canvas_w * scale)))
        new_h = max(1, int(round(canvas_h * scale)))

        fitted = canvas.resize((new_w, new_h), Image.Resampling.LANCZOS)
        page = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        ox = (page_w - new_w) // 2
        oy = (page_h - new_h) // 2
        page.paste(fitted, (ox, oy))
        page.save(out_pdf, format="PDF", resolution=float(dpi))


# ---------------------------------------------------------------------------
# Visual Row-by-Row Knitting Stitch Group Guide (Multi-page PDF)
# ---------------------------------------------------------------------------
def _draw_stitch_group_pill(
    canvas: Image.Image,
    x: int,
    cy: int,
    height: int,
    fill_rgb: Tuple[int, int, int],
    label_text: str,
    font: ImageFont.ImageFont,
) -> int:
    """
    Draws a coloured outer pill (circular end-caps) with a white inner pill
    and bold black text formatted as 'CODE:K/p COUNT'.
    """
    tmp = Image.new("RGB", (10, 10))
    tdraw = ImageDraw.Draw(tmp)
    bb = tdraw.textbbox((0, 0), label_text, font=font)
    tw = bb[2] - bb[0]

    inner_h = max(24, int(round(height * 0.72)))
    inner_pad_x = max(12, int(round(height * 0.26)))
    inner_w = max(inner_h, tw + inner_pad_x * 2)

    ring_thick = max(6, int(round(height * 0.14)))
    outer_w = inner_w + ring_thick * 2
    outer_h = max(height, inner_h + ring_thick * 2)

    scale = 4
    pad = 4
    w_px = outer_w + pad * 2
    h_px = outer_h + pad * 2

    hi = Image.new("RGBA", (w_px * scale, h_px * scale), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hi)

    lum = 0.299 * fill_rgb[0] + 0.587 * fill_rgb[1] + 0.114 * fill_rgb[2]
    ring_outline = (55, 55, 55, 255) if lum > 180 else (45, 45, 45, 255)

    ox1 = pad * scale
    oy1 = pad * scale
    ox2 = (pad + outer_w) * scale
    oy2 = (pad + outer_h) * scale
    orad = (outer_h * scale) / 2.0

    hdraw.rounded_rectangle(
        [ox1, oy1, ox2 - 1, oy2 - 1],
        radius=orad,
        fill=(*fill_rgb, 255),
        outline=ring_outline,
        width=max(2, int(round(2 * scale))),
    )

    ix1 = (pad + (outer_w - inner_w) // 2) * scale
    iy1 = (pad + (outer_h - inner_h) // 2) * scale
    ix2 = (pad + (outer_w + inner_w) // 2) * scale
    iy2 = (pad + (outer_h + inner_h) // 2) * scale
    irad = (inner_h * scale) / 2.0

    hdraw.rounded_rectangle(
        [ix1, iy1, ix2 - 1, iy2 - 1],
        radius=irad,
        fill=(255, 255, 255, 255),
        outline=(80, 80, 80, 255),
        width=max(1, int(round(1.5 * scale))),
    )

    badge_img = hi.resize((w_px, h_px), resample=Image.Resampling.LANCZOS)
    top_y = cy - h_px // 2
    canvas.paste(badge_img, (x - pad, top_y), badge_img)

    bdraw = ImageDraw.Draw(canvas)
    inner_cx = x + outer_w // 2
    tx = inner_cx - (bb[0] + bb[2]) // 2
    ty = cy - (bb[1] + bb[3]) // 2
    bdraw.text((tx, ty), label_text, fill=(15, 15, 15), font=font)

    return outer_w


def _wrap_text_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur: List[str] = []
    for w in words:
        trial = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), trial, font=font)
        if (bb[2] - bb[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _draw_guide_thumbnail(
    draw: ImageDraw.ImageDraw,
    canvas: Image.Image,
    grid: np.ndarray,
    palette_rgb: Sequence[Tuple[int, int, int]],
    right_x: int,
    top_y: int,
    max_w: int,
    max_h: int,
    label_font: ImageFont.ImageFont,
    stitch_type: str = "knit",
) -> Tuple[int, int]:
    """
    Draws a labelled stitch-grid preview thumbnail in the top-right header area.
    Returns (box_left, box_bottom) so header layout can keep clear of it.
    """
    rows, cols = grid.shape
    aspect = STITCH_ASPECT.get(stitch_type, 0.78)
    grid_aspect = (cols * aspect) / max(1, rows)

    lbl = "PREVIEW"
    lbb = draw.textbbox((0, 0), lbl, font=label_font)
    lbl_h = (lbb[3] - lbb[1]) + 6

    avail_h = max(60, max_h - lbl_h - 10)
    avail_w = max(60, max_w - 12)

    if grid_aspect >= 1.0:
        thumb_w = avail_w
        thumb_h = max(24, int(round(thumb_w / grid_aspect)))
        if thumb_h > avail_h:
            thumb_h = avail_h
            thumb_w = max(24, int(round(thumb_h * grid_aspect)))
    else:
        thumb_h = avail_h
        thumb_w = max(24, int(round(thumb_h * grid_aspect)))
        if thumb_w > avail_w:
            thumb_w = avail_w
            thumb_h = max(24, int(round(thumb_w / grid_aspect)))

    box_w = thumb_w + 12
    box_h = thumb_h + lbl_h + 10
    bx1 = right_x - box_w
    by1 = top_y
    bx2 = right_x
    by2 = by1 + box_h

    draw.rectangle([bx1, by1, bx2, by2], fill=(255, 255, 255), outline=(175, 175, 175), width=2)
    tx_lbl = (bx1 + bx2) // 2 - (lbb[2] - lbb[0]) // 2
    draw.text((tx_lbl, by1 + 4), lbl, fill=(40, 40, 40), font=label_font)

    mini_arr = np.zeros((rows, cols, 3), dtype=np.uint8)
    for idx, rgb in enumerate(palette_rgb):
        mini_arr[grid == idx] = rgb

    # Expand along width if aspect < 1 (knit stitches are narrower than tall)
    vis_cols = max(1, int(round(cols * aspect)))
    vis_rows = rows
    vis_img = Image.fromarray(mini_arr, mode="RGB").resize((vis_cols, vis_rows), Image.Resampling.NEAREST)
    thumb_img = vis_img.resize((thumb_w, thumb_h), Image.Resampling.NEAREST)

    px = bx1 + (box_w - thumb_w) // 2
    py = by1 + lbl_h + 4
    canvas.paste(thumb_img, (px, py))
    draw.rectangle([px, py, px + thumb_w, py + thumb_h], outline=(130, 130, 130), width=1)

    return bx1, by2


def render_knitting_stitch_group_pdf(
    grid: np.ndarray,
    palette_rgb: Sequence[Tuple[int, int, int]],
    palette_names: Sequence[str],
    palette_codes: Sequence[str],
    out_pdf: str,
    title_stem: str,
    page_size: str = "a4",
    orientation: str = "auto",
    in_the_round: bool = False,
    stitch_type: str = "knit",
) -> None:
    """
    Generates a multi-page printable PDF with row-by-row stockinette stitch-group pills
    (COLOUR:K/p COUNT) and a top-right preview thumbnail on each page.
    """
    rows, _cols = grid.shape
    dpi = 300
    pw_in, ph_in = PAGE_SIZES_INCHES.get(page_size.lower(), PAGE_SIZES_INCHES["a4"])
    eff_orient = orientation.lower()
    if eff_orient == "auto":
        eff_orient = "portrait"
    if eff_orient == "landscape":
        pw_in, ph_in = ph_in, pw_in

    page_w = int(round(pw_in * dpi))
    page_h = int(round(ph_in * dpi))
    pad_x = int(round(0.50 * dpi))
    pad_y = int(round(0.42 * dpi))

    title_font = load_font(31, bold=True)
    guide_font = load_font(19, bold=False)
    guide_bold = load_font(19, bold=True)
    row_font = load_font(23, bold=True)
    pill_font = load_font(19, bold=True)
    key_code_font = load_font(16, bold=True)
    preview_font = load_font(15, bold=True)
    footer_font = load_font(18, bold=False)

    pill_h = 46
    pill_gap_x = 10
    wrap_line_step = 58
    row_step = 66
    wrapped_row_extra_gap = 10

    thumb_max_w = int(round(page_w * 0.16))
    thumb_max_h = 215

    pages: List[Image.Image] = []

    def start_new_page(page_num: int) -> Tuple[Image.Image, ImageDraw.ImageDraw, int]:
        pg = Image.new("RGB", (page_w, page_h), (248, 248, 248))
        dr = ImageDraw.Draw(pg)
        y = pad_y

        thumb_left, thumb_bottom = _draw_guide_thumbnail(
            draw=dr,
            canvas=pg,
            grid=grid,
            palette_rgb=palette_rgb,
            right_x=page_w - pad_x,
            top_y=pad_y,
            max_w=thumb_max_w,
            max_h=thumb_max_h,
            label_font=preview_font,
            stitch_type=stitch_type,
        )
        thumb_gap = 28
        left_text_max_w = max(300, (thumb_left - thumb_gap) - pad_x)

        if page_num == 1:
            title_lines = _wrap_text_lines(
                dr,
                f"Row-by-Row Stockinette Stitch Group Guide — {title_stem}",
                title_font,
                left_text_max_w,
            )
            for tline in title_lines:
                dr.text((pad_x, y), tline, fill=(20, 20, 20), font=title_font)
                y += 38
            y += 4

            ex_code = palette_codes[0] if palette_codes else "C1"
            ex_name = palette_names[0] if palette_names else "Color 1"
            ex_count = min(23, _cols)
            if in_the_round:
                guide_text = (
                    "How to read: Worked in the round — every row is Right Side (RS, worked right-to-left) and Knit (K). "
                    "Each stitch group has a coloured outer pill with a white centre and black text formatted as "
                    f"COLOUR:K COUNT (e.g. {ex_code}:K {ex_count} = {ex_count} {ex_name} knit stitches)."
                )
            else:
                guide_text = (
                    "How to read: Odd rows are Right Side (RS, worked right-to-left) and Knit (K); even rows are Wrong Side "
                    "(WS, worked left-to-right) and Purl (p). Each stitch group has a coloured outer pill with a white centre "
                    f"and black text formatted as COLOUR:K/p COUNT (e.g. {ex_code}:K {ex_count} = {ex_count} {ex_name} knit stitches; "
                    f"{ex_code}:p {ex_count} = {ex_count} {ex_name} purl stitches)."
                )
            for line in _wrap_text_lines(dr, guide_text, guide_font, left_text_max_w):
                dr.text((pad_x, y), line, fill=(50, 50, 50), font=guide_font)
                y += 25
            y += 8
        else:
            dr.text(
                (pad_x, y),
                f"Row-by-Row Stockinette Stitch Group Guide — {title_stem} (cont.)",
                fill=(40, 40, 40),
                font=guide_bold,
            )
            y += 32

        # Shade key wraps cleanly alongside thumbnail first, then full width below thumbnail if needed
        dr.text((pad_x, y), "Shade Key:", fill=(25, 25, 25), font=guide_bold)
        key_indent = pad_x + 118
        kx = key_indent

        for rgb, name, code in zip(palette_rgb, palette_names, palette_codes):
            lbl = f"{code} = {name}"
            lbb = dr.textbbox((0, 0), lbl, font=guide_font)
            item_w = 44 + 8 + (lbb[2] - lbb[0]) + 22
            avail_right = (thumb_left - thumb_gap) if y < (thumb_bottom - 10) else (page_w - pad_x)
            if kx + item_w > avail_right and kx > key_indent:
                y += 35
                avail_right = (thumb_left - thumb_gap) if y < (thumb_bottom - 10) else (page_w - pad_x)
                kx = key_indent

            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            dr.rounded_rectangle([kx, y - 2, kx + 44, y + 27], radius=8, fill=rgb, outline=(60, 60, 60), width=2)
            c_col = (255, 255, 255) if lum < 125 else (20, 20, 20)
            cbb = dr.textbbox((0, 0), code, font=key_code_font)
            dr.text(
                (kx + 22 - (cbb[0] + cbb[2]) // 2, y + 12 - (cbb[1] + cbb[3]) // 2),
                code,
                fill=c_col,
                font=key_code_font,
            )
            dr.text((kx + 52, y + 1), lbl, fill=(30, 30, 30), font=guide_font)
            kx += item_w

        y = max(y + 38, thumb_bottom + 14)
        dr.line([(pad_x, y), (page_w - pad_x, y)], fill=(200, 200, 200), width=2)
        y += 22
        return pg, dr, y

    page_num = 1
    page, draw, y = start_new_page(page_num)
    bottom_limit = page_h - pad_y - 36

    sample_lbl = f"Row {rows:03d} [WS (L->R) Purl]:"
    sbb = draw.textbbox((0, 0), sample_lbl, font=row_font)
    indent_x = pad_x + (sbb[2] - sbb[0]) + 22

    tmp_img = Image.new("RGB", (10, 10))
    tmp_draw = ImageDraw.Draw(tmp_img)

    def measure_pill_w(text: str) -> int:
        bb = tmp_draw.textbbox((0, 0), text, font=pill_font)
        tw = bb[2] - bb[0]
        inner_h = max(24, int(round(pill_h * 0.72)))
        inner_pad_x = max(12, int(round(pill_h * 0.26)))
        inner_w = max(inner_h, tw + inner_pad_x * 2)
        ring_thick = max(6, int(round(pill_h * 0.14)))
        return inner_w + ring_thick * 2

    for r_num in range(1, rows + 1):
        direction, stitch_char, runs = extract_row_runs(
            grid, r_num, stitch_type="knit", in_the_round=in_the_round
        )
        sim_x = indent_x
        lines_needed = 1
        for val, cnt in runs:
            bw = measure_pill_w(f"{palette_codes[val]}:{stitch_char} {cnt}")
            if sim_x + bw > page_w - pad_x and sim_x > indent_x:
                lines_needed += 1
                sim_x = indent_x
            sim_x += bw + pill_gap_x

        extra_wrap = wrapped_row_extra_gap if lines_needed > 1 else 0
        needed_h = row_step + (lines_needed - 1) * wrap_line_step + extra_wrap
        if y + needed_h > bottom_limit:
            pages.append(page)
            page_num += 1
            page, draw, y = start_new_page(page_num)

        row_top = y - 3
        row_bottom = y + needed_h - 9
        if r_num % 2 == 0:
            draw.rounded_rectangle(
                [pad_x - 10, row_top, page_w - pad_x + 10, row_bottom],
                radius=10,
                fill=(239, 241, 244),
            )
        if lines_needed > 1:
            # Subtle left accent bar on multi-line dense rows so wrapped lines stay visually grouped
            draw.rounded_rectangle(
                [pad_x - 10, row_top + 4, pad_x - 4, row_bottom - 4],
                radius=3,
                fill=(130, 145, 165),
            )

        label = f"Row {r_num:03d} [{direction}]:"
        draw.text((pad_x, y + 10), label, fill=(25, 25, 25), font=row_font)
        cx = indent_x
        cy = y + 26

        for val, cnt in runs:
            b_text = f"{palette_codes[val]}:{stitch_char} {cnt}"
            bw = measure_pill_w(b_text)
            if cx + bw > page_w - pad_x and cx > indent_x:
                cy += wrap_line_step
                cx = indent_x
            drawn_w = _draw_stitch_group_pill(page, cx, cy, pill_h, palette_rgb[val], b_text, pill_font)
            cx += drawn_w + pill_gap_x

        y = max(y + row_step + extra_wrap, cy + 40 + extra_wrap)

    pages.append(page)

    total_pages = len(pages)
    for idx, pg in enumerate(pages, start=1):
        dr = ImageDraw.Draw(pg)
        ft = f"Page {idx} of {total_pages}"
        fbb = dr.textbbox((0, 0), ft, font=footer_font)
        dr.text(
            (page_w - pad_x - (fbb[2] - fbb[0]), page_h - pad_y + 4),
            ft,
            fill=(110, 110, 110),
            font=footer_font,
        )

    pages[0].save(
        out_pdf,
        format="PDF",
        resolution=float(dpi),
        save_all=True,
        append_images=pages[1:],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert line art or colour artwork into knitting, single-crochet, or cross-stitch patterns."
    )
    parser.add_argument("image", help="Path to input image (PNG, JPG, etc.)")
    parser.add_argument(
        "-w", "--width", type=int, default=80,
        help="Target chart width in stitches (default: 80)"
    )
    parser.add_argument(
        "-s", "--stitch-type",
        choices=["knit", "single_crochet", "cross_stitch"],
        default="knit",
        help="Stitch aspect ratio and instruction style (default: knit)"
    )
    parser.add_argument(
        "-m", "--mode",
        choices=["auto", "lineart", "palette"],
        default="auto",
        help="Quantization mode: auto, binary lineart, or multi-colour palette (default: auto)"
    )
    parser.add_argument(
        "-c", "--colors", type=int, default=2,
        help="Number of colours when quantizing automatically in palette mode (default: 2)"
    )
    parser.add_argument(
        "--palette-json", type=str, default=None,
        help="Path to JSON file defining custom yarn/thread RGB colours and names"
    )
    parser.add_argument(
        "--thicken-lines", type=int, default=0,
        help="Thicken dark line art before resizing (0 = off, 1-3 = stronger; default: 0)"
    )
    parser.add_argument(
        "--threshold", type=int, default=180,
        help="Luminance threshold (0-255) for binary lineart mode (default: 180)"
    )
    parser.add_argument(
        "--named-stitches", action="store_true",
        help="Include yarn colour names alongside stitch codes in .txt pattern output"
    )
    parser.add_argument(
        "--no-crosses", action="store_true",
        help="Omit X overlays on cross-stitch grid cells"
    )
    parser.add_argument(
        "--in-the-round", action="store_true",
        help="Work every row as Right Side (RS, right-to-left) rather than alternating RS/WS"
    )
    parser.add_argument(
        "--no-stitch-groups", action="store_true",
        help="Skip generating the visual row-by-row stitch group PDF for knitting patterns"
    )
    parser.add_argument(
        "--page-size", choices=["a4", "letter"], default="a4",
        help="Printable PDF page size (default: a4)"
    )
    parser.add_argument(
        "--orientation", choices=["auto", "portrait", "landscape"], default="auto",
        help="Printable PDF page orientation (default: auto)"
    )
    parser.add_argument(
        "-o", "--output-prefix", type=str, default=None,
        help="Output filename prefix (defaults to input image stem)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stem = args.output_prefix or os.path.splitext(os.path.basename(args.image))[0]

    grid, palette_rgb, palette_names, palette_codes, eff_mode = prepare_stitch_grid(
        image_path=args.image,
        width_stitches=args.width,
        stitch_type=args.stitch_type,
        mode=args.mode,
        num_colors=args.colors,
        palette_json=args.palette_json,
        thicken_lines=args.thicken_lines,
        threshold=args.threshold,
    )

    rows, cols = grid.shape
    out_jpg = f"{stem}_detailed_swatch.jpg"
    out_pdf = f"{stem}_detailed_swatch.pdf"
    out_txt = f"{stem}_swatch_pattern.txt"
    out_csv = f"{stem}_swatch_grid.csv"
    out_groups_pdf = f"{stem}_stitch_groups.pdf"

    render_swatch_chart(
        grid=grid,
        palette_rgb=palette_rgb,
        palette_names=palette_names,
        out_jpg=out_jpg,
        out_pdf=out_pdf,
        stitch_type=args.stitch_type,
        no_crosses=args.no_crosses,
        page_size=args.page_size,
        orientation=args.orientation,
    )

    counts = save_txt_pattern(
        grid=grid,
        palette_rgb=palette_rgb,
        palette_names=palette_names,
        palette_codes=palette_codes,
        out_txt=out_txt,
        stitch_type=args.stitch_type,
        named_stitches=args.named_stitches,
        in_the_round=args.in_the_round,
    )

    save_csv_grid(grid, out_csv)

    generated_files = [out_jpg, f"pdf={out_pdf} ({args.page_size})", out_txt, out_csv]

    # Visual row-by-row stitch group PDF is generated exclusively for knitting patterns
    if args.stitch_type == "knit" and not args.no_stitch_groups:
        render_knitting_stitch_group_pdf(
            grid=grid,
            palette_rgb=palette_rgb,
            palette_names=palette_names,
            palette_codes=palette_codes,
            out_pdf=out_groups_pdf,
            title_stem=stem,
            page_size=args.page_size,
            orientation=args.orientation,
            in_the_round=args.in_the_round,
            stitch_type=args.stitch_type,
        )
        generated_files.append(f"stitch_groups={out_groups_pdf}")

    print(
        f"Generated {cols}x{rows} [{args.stitch_type}, {eff_mode}, "
        f"{len(palette_rgb)} cols, {len(palette_rgb)} key rows] -> "
        + ", ".join(generated_files)
    )
    print(f"Palette RGB: {palette_rgb}")
    print(f"Palette Codes: {dict(zip(palette_names, palette_codes))}")
    print(f"Stitch counts: {counts}")


if __name__ == "__main__":
    main()
