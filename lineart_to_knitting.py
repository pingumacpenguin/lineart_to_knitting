import argparse
import csv
from pathlib import Path
from typing import Literal, Optional, Sequence
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CraftMode = Literal["knit", "single_crochet", "cross_stitch"]
ThresholdMode = Literal["fixed", "otsu", "local"]
ColorMode = Literal["bw", "palette"]

DEFAULT_ASPECT_RATIOS: dict[CraftMode, float] = {
    "knit": 0.80,
    "single_crochet": 1.00,
    "cross_stitch": 1.00,
}


def resolve_aspect_ratio(
    craft: CraftMode,
    stitch_aspect_ratio: Optional[float] = None,
    sts_per_inch: Optional[float] = None,
    rows_per_inch: Optional[float] = None,
) -> float:
    if stitch_aspect_ratio is not None:
        if stitch_aspect_ratio <= 0:
            raise ValueError("stitch_aspect_ratio must be positive.")
        return stitch_aspect_ratio

    if sts_per_inch is not None and rows_per_inch is not None:
        if sts_per_inch <= 0 or rows_per_inch <= 0:
            raise ValueError("sts_per_inch and rows_per_inch must be positive.")
        return rows_per_inch / sts_per_inch

    return DEFAULT_ASPECT_RATIOS[craft]


def otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)

    sum_bg = 0.0
    weight_bg = 0
    best_var = -1.0
    best_thresh = 128

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = t

    return int(best_thresh)


def local_threshold_mask(gray: np.ndarray, window_size: int = 15, bias: int = 12) -> np.ndarray:
    radius = max(1.0, (window_size - 1) / 2.0)
    pil_gray = Image.fromarray(gray, mode="L")
    local_mean = np.asarray(
        pil_gray.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32
    )
    return gray.astype(np.float32) < (local_mean - bias)


def load_label_font(size_px: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "DejaVuSans-Bold.ttf",
        "Arial Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def extract_chroma_aware_palette(
    rgb_arr: np.ndarray,
    num_colors: int = 6,
    bg_rgb: tuple[int, int, int] = (250, 250, 250),
    dark_rgb: tuple[int, int, int] = (32, 32, 32),
) -> list[tuple[int, int, int]]:
    """
    Build a small yarn palette that preserves minority saturated hues (red, orange, green)
    instead of letting large white/black areas consume all slots.
    """
    flat = rgb_arr.reshape(-1, 3).astype(np.float32)
    luma = 0.299 * flat[:, 0] + 0.587 * flat[:, 1] + 0.114 * flat[:, 2]
    chroma = np.max(flat, axis=1) - np.min(flat, axis=1)

    has_white = bool(np.any((luma > 235) & (chroma < 20)))
    has_black = bool(np.any((luma < 85) & (chroma < 35)))

    fixed_anchors: list[tuple[int, int, int]] = []
    if has_white:
        fixed_anchors.append(bg_rgb)
    if has_black:
        fixed_anchors.append(dark_rgb)

    remaining_slots = max(1, num_colors - len(fixed_anchors))

    chromatic_mask = ~((luma > 238) & (chroma < 18)) & ~((luma < 75) & (chroma < 30))
    candidates = flat[chromatic_mask]

    if len(candidates) == 0:
        return fixed_anchors if fixed_anchors else [bg_rgb, dark_rgb]

    cand_chroma = np.max(candidates, axis=1) - np.min(candidates, axis=1)
    weights = 1.0 + (cand_chroma / 32.0) ** 2

    chosen: list[np.ndarray] = []
    first_idx = int(np.argmax(weights))
    chosen.append(candidates[first_idx])

    for _ in range(remaining_slots - 1):
        chosen_arr = np.stack(chosen, axis=0)
        diff = candidates[:, None, :] - chosen_arr[None, :, :]
        min_dist_sq = np.min(np.sum(diff * diff, axis=-1), axis=1)
        score = min_dist_sq * weights
        next_idx = int(np.argmax(score))
        if min_dist_sq[next_idx] < 400.0:
            break
        chosen.append(candidates[next_idx])

    centers = np.array(
        [list(c) for c in fixed_anchors] + [c.tolist() for c in chosen],
        dtype=np.float32,
    )
    n_fixed = len(fixed_anchors)

    for _ in range(8):
        diff = flat[:, None, :] - centers[None, :, :]
        labels = np.argmin(np.sum(diff * diff, axis=-1), axis=1)
        for k in range(n_fixed, len(centers)):
            members = flat[labels == k]
            if len(members) > 0:
                centers[k] = np.median(members, axis=0)

    pal: list[tuple[int, int, int]] = []
    for c in centers:
        rgb = (int(round(c[0])), int(round(c[1])), int(round(c[2])))
        if rgb not in pal:
            pal.append(rgb)
    return pal


def quantize_rgb_grid(
    resized_rgb: Image.Image,
    num_colors: int = 6,
    palette_rgb: Optional[Sequence[tuple[int, int, int]]] = None,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    arr = np.asarray(resized_rgb, dtype=np.uint8)

    if palette_rgb is not None and len(palette_rgb) > 0:
        pal = [tuple(int(v) for v in c) for c in palette_rgb]
    else:
        pal = extract_chroma_aware_palette(arr, num_colors=num_colors)

    arr_f = arr.astype(np.float32)
    pal_f = np.asarray(pal, dtype=np.float32)
    diff = arr_f[:, :, None, :] - pal_f[None, None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    idx_grid = np.argmin(dist_sq, axis=-1).astype(np.int32)
    return idx_grid, pal


def contrasting_cell_overlays(rgb: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    r, g, b = rgb
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    if luma < 90:
        border = (min(255, r + 95), min(255, g + 95), min(255, b + 95))
        cross = (min(255, r + 125), min(255, g + 125), min(255, b + 125))
    elif luma > 225:
        border = (150, 150, 150)
        cross = (195, 195, 195)
    else:
        border = (max(0, int(r * 0.62)), max(0, int(g * 0.62)), max(0, int(b * 0.62)))
        cross = (max(0, int(r * 0.78)), max(0, int(g * 0.78)), max(0, int(b * 0.78)))
    return border, cross


def layout_swatch_key_rows(
    pal: Sequence[tuple[int, int, int]],
    symbols: Sequence[str],
    counts: Sequence[int],
    key_font,
    swatch_size: int,
    available_width: float,
) -> list[list[tuple[int, tuple[int, int, int], str, float, float, float]]]:
    """
    Wrap colour swatch key entries onto multiple rows when they exceed available_width.
    Returns a list of rows; each item is:
      (color_idx, rgb, label_text, item_w, text_w, text_h)
    """
    items = []
    for i, rgb in enumerate(pal):
        label_text = f"[{symbols[i]}] {counts[i]} Stitches"
        bbox = key_font.getbbox(label_text)
        text_w = float(bbox[2] - bbox[0])
        text_h = float(bbox[3] - bbox[1])
        item_w = float(swatch_size) + 14.0 + text_w + 34.0
        items.append((i, rgb, label_text, item_w, text_w, text_h))

    rows_out: list[list] = []
    cur_row: list = []
    cur_w = 0.0
    max_w = max(80.0, available_width)

    for item in items:
        item_w = item[3]
        if cur_row and (cur_w + item_w > max_w):
            rows_out.append(cur_row)
            cur_row = [item]
            cur_w = item_w
        else:
            cur_row.append(item)
            cur_w += item_w

    if cur_row:
        rows_out.append(cur_row)

    return rows_out


def build_pattern_thumbnail(
    color_grid: np.ndarray,
    pal: Sequence[tuple[int, int, int]],
    max_w: int,
    max_h: int,
) -> Image.Image:
    """Render a crisp miniature preview of the quantized stitch pattern."""
    rows, cols = color_grid.shape
    pal_arr = np.asarray(pal, dtype=np.uint8)
    preview_rgb = pal_arr[np.clip(color_grid, 0, len(pal) - 1)]
    raw_img = Image.fromarray(preview_rgb, mode="RGB")

    safe_w = max(24, max_w)
    safe_h = max(24, max_h)
    scale = min(safe_w / max(1, cols), safe_h / max(1, rows))
    thumb_w = max(1, int(round(cols * scale)))
    thumb_h = max(1, int(round(rows * scale)))

    return raw_img.resize((thumb_w, thumb_h), Image.Resampling.NEAREST)


def input_stem(input_path: str) -> str:
    return Path(input_path).stem or "output"


def default_chart_jpg_for_input(input_path: str) -> str:
    return f"{input_stem(input_path)}_detailed_swatch.jpg"


def default_text_txt_for_input(input_path: str) -> str:
    return f"{input_stem(input_path)}_swatch_pattern.txt"


def default_csv_for_input(input_path: str) -> str:
    return f"{input_stem(input_path)}_swatch_grid.csv"


def build_detailed_swatch_mask(
    input_path: str,
    width_stitches: int,
    craft: CraftMode = "knit",
    stitch_aspect_ratio: Optional[float] = None,
    sts_per_inch: Optional[float] = None,
    rows_per_inch: Optional[float] = None,
    color_mode: ColorMode = "palette",
    num_colors: int = 6,
    palette_rgb: Optional[Sequence[tuple[int, int, int]]] = None,
    crop_box: Optional[tuple[int, int, int, int]] = None,
    stroke_boost_size: int = 0,
    unsharp_radius: float = 1.0,
    unsharp_percent: int = 120,
    threshold_mode: ThresholdMode = "local",
    threshold: int = 160,
    local_window: int = 15,
    local_bias: int = 12,
    out_chart_jpg: Optional[str] = None,
    out_text_txt: Optional[str] = None,
    out_csv_path: Optional[str] = None,
    cell_px: int = 24,
    grid_every: int = 10,
    draw_crosses: bool = True,
    show_thumbnail: bool = True,
) -> np.ndarray:
    if out_chart_jpg is None:
        out_chart_jpg = default_chart_jpg_for_input(input_path)
    if out_text_txt is None:
        out_text_txt = default_text_txt_for_input(input_path)
    if out_csv_path is None:
        out_csv_path = default_csv_for_input(input_path)

    ratio = resolve_aspect_ratio(
        craft=craft,
        stitch_aspect_ratio=stitch_aspect_ratio,
        sts_per_inch=sts_per_inch,
        rows_per_inch=rows_per_inch,
    )

    img = Image.open(input_path).convert("RGBA")
    if crop_box is not None:
        img = img.crop(crop_box)

    white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    flat_rgba = Image.alpha_composite(white_bg, img)

    orig_w, orig_h = flat_rgba.size
    if orig_w == 0 or orig_h == 0:
        raise ValueError("Input image has invalid dimensions.")

    height_rows = max(1, round(width_stitches * (orig_h / orig_w) * ratio))

    if color_mode == "palette":
        flat_rgb = flat_rgba.convert("RGB")
        resized_rgb = flat_rgb.resize((width_stitches, height_rows), Image.Resampling.BILINEAR)
        color_grid, pal = quantize_rgb_grid(
            resized_rgb=resized_rgb,
            num_colors=num_colors,
            palette_rgb=palette_rgb,
        )
    elif color_mode == "bw":
        flat_gray = flat_rgba.convert("L")
        if stroke_boost_size and stroke_boost_size >= 3 and stroke_boost_size % 2 == 1:
            flat_gray = flat_gray.filter(ImageFilter.MinFilter(stroke_boost_size))
        if unsharp_percent > 0:
            flat_gray = flat_gray.filter(
                ImageFilter.UnsharpMask(radius=unsharp_radius, percent=unsharp_percent, threshold=3)
            )
        resized_gray = flat_gray.resize((width_stitches, height_rows), Image.Resampling.LANCZOS)
        gray = np.asarray(resized_gray, dtype=np.uint8)
        if threshold_mode == "fixed":
            fg_mask = gray < threshold
        elif threshold_mode == "otsu":
            t = otsu_threshold(gray)
            fg_mask = gray < t
        elif threshold_mode == "local":
            fg_mask = local_threshold_mask(gray, window_size=local_window, bias=local_bias)
        else:
            raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
        pal = [(250, 250, 250), (28, 28, 28)]
        color_grid = fg_mask.astype(np.int32)
    else:
        raise ValueError(f"Unknown color_mode: {color_mode}")

    rows, cols = color_grid.shape
    symbols = [str(i) for i in range(len(pal))]
    counts = [int(np.sum(color_grid == i)) for i in range(len(pal))]

    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for r in range(rows):
            writer.writerow([int(color_grid[r, c]) for c in range(cols)])

    row_order = range(rows - 1, -1, -1) if craft != "cross_stitch" else range(0, rows)
    legend_parts = [f"{symbols[i]}=RGB{pal[i]} ({counts[i]} Stitches)" for i in range(len(pal))]
    text_lines = [
        f"Craft: {craft} | Mode: {color_mode} | Size: {cols} wide x {rows} high (aspect ratio={ratio:.2f})",
        "Legend: " + ", ".join(legend_parts),
        "",
    ]
    for display_idx, r in enumerate(row_order, start=1):
        row_chars = [symbols[int(color_grid[r, c])] for c in range(cols)]
        visual_row = "".join(row_chars)

        runs = []
        cur_sym = row_chars[0]
        count = 1
        for ch in row_chars[1:]:
            if ch == cur_sym:
                count += 1
            else:
                runs.append(f"{count}{cur_sym}")
                cur_sym = ch
                count = 1
        runs.append(f"{count}{cur_sym}")

        text_lines.append(f"Row {display_idx:02d}: {', '.join(runs)}   | {visual_row}")

    with open(out_text_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines) + "\n")

    label_font_size = max(32, int(cell_px * 1.40))
    font = load_label_font(label_font_size)

    key_font_size = max(28, int(label_font_size * 0.90))
    key_font = load_label_font(key_font_size)

    preview_caption_size = max(18, int(key_font_size * 0.70))
    preview_caption_font = load_label_font(preview_caption_size)

    grid_w = cols * cell_px
    grid_h = rows * cell_px
    margin_bottom = max(56, label_font_size + 20)
    margin_left = max(92, int(label_font_size * 2.4) + 20)
    margin_right = max(92, int(label_font_size * 2.4) + 20)

    key_row_h = max(56, key_font_size + 22)
    key_row_gap = 12
    key_pad_y = 14
    swatch_size = max(38, key_row_h - 8)

    caption_text = "PREVIEW"
    cap_bbox = preview_caption_font.getbbox(caption_text)
    caption_h = float(cap_bbox[3] - cap_bbox[1]) + 6.0 if show_thumbnail else 0.0

    thumb_max_h = max(384, min(720, int(cell_px * 26.0))) if show_thumbnail else 0
    thumb_max_w = max(384, min(800, int(grid_w * 0.65))) if show_thumbnail else 0
    thumb_gap = 28 if show_thumbnail else 0
    swatch_avail_w = float(grid_w) - (float(thumb_max_w + thumb_gap) if show_thumbnail else 0.0)

    key_rows = layout_swatch_key_rows(
        pal=pal,
        symbols=symbols,
        counts=counts,
        key_font=key_font,
        swatch_size=swatch_size,
        available_width=swatch_avail_w,
    )
    num_key_rows = max(1, len(key_rows))
    swatch_block_h = (
        key_pad_y * 2
        + num_key_rows * key_row_h
        + max(0, num_key_rows - 1) * key_row_gap
    )
    thumb_block_h = (key_pad_y * 2 + caption_h + thumb_max_h) if show_thumbnail else 0
    key_height = int(round(max(swatch_block_h, thumb_block_h)))

    col_label_band = max(56, label_font_size + 20)
    margin_top = int(round(key_height + col_label_band))

    chart_w = int(round(margin_left + grid_w + margin_right))
    chart_h = int(round(margin_top + grid_h + margin_bottom))

    chart = Image.new("RGB", (chart_w, chart_h), (242, 242, 242))
    draw = ImageDraw.Draw(chart)

    def draw_text_with_font(text: str, x: float, y: float, fnt, fill=(30, 30, 30), center: bool = False):
        bbox = draw.textbbox((0, 0), text, font=fnt)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        px = (x - tw / 2) if center else x
        py = (y - th / 2) if center else y
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            draw.text((px + dx, py + dy), text, fill=fill, font=fnt)

    for row_idx, r_items in enumerate(key_rows):
        cur_x = float(margin_left)
        row_top = float(key_pad_y + row_idx * (key_row_h + key_row_gap))
        swatch_y0 = row_top + (key_row_h - swatch_size) / 2.0
        row_cy = row_top + key_row_h / 2.0

        for _, rgb, label_text, item_w, _, _ in r_items:
            border_col, _ = contrasting_cell_overlays(rgb)
            draw.rectangle(
                [cur_x, swatch_y0, cur_x + swatch_size, swatch_y0 + swatch_size],
                fill=rgb,
                outline=border_col,
                width=2,
            )
            draw_text_with_font(
                label_text,
                cur_x + swatch_size + 12.0,
                row_cy,
                fnt=key_font,
                fill=(30, 30, 30),
                center=False,
            )
            cur_x += item_w

    if show_thumbnail:
        thumb_img = build_pattern_thumbnail(
            color_grid=color_grid,
            pal=pal,
            max_w=thumb_max_w,
            max_h=thumb_max_h,
        )
        tw, th = thumb_img.size
        thumb_x0 = margin_left + grid_w - tw
        unit_h = caption_h + th
        unit_top = key_pad_y + (key_height - key_pad_y * 2 - unit_h) / 2.0
        cap_cx = thumb_x0 + tw / 2.0
        cap_cy = unit_top + caption_h / 2.0 - 2.0
        draw_text_with_font(
            caption_text,
            cap_cx,
            cap_cy,
            fnt=preview_caption_font,
            fill=(85, 85, 85),
            center=True,
        )
        thumb_y0 = int(round(unit_top + caption_h))
        chart.paste(thumb_img, (thumb_x0, thumb_y0))
        draw.rectangle(
            [thumb_x0 - 1, thumb_y0 - 1, thumb_x0 + tw, thumb_y0 + th],
            outline=(110, 110, 110),
            width=1,
        )

    draw.line(
        [(margin_left, key_height), (margin_left + grid_w, key_height)],
        fill=(200, 200, 200),
        width=1,
    )

    col_label_y_top = key_height + col_label_band / 2.0

    draw.rectangle(
        [margin_left - 1, margin_top - 1, margin_left + grid_w, margin_top + grid_h],
        outline=(90, 90, 90),
        width=1,
    )

    pad = max(4, cell_px // 4)
    cross_w = max(1, cell_px // 12)

    for r in range(rows):
        for c in range(cols):
            x0 = margin_left + c * cell_px
            y0 = margin_top + r * cell_px
            x1 = x0 + cell_px - 1
            y1 = y0 + cell_px - 1

            fill_col = pal[int(color_grid[r, c])]
            border_col, cross_col = contrasting_cell_overlays(fill_col)

            draw.rectangle([x0, y0, x1, y1], fill=fill_col, outline=border_col, width=1)

            if draw_crosses:
                draw.line([(x0 + pad, y0 + pad), (x1 - pad, y1 - pad)], fill=cross_col, width=cross_w)
                draw.line([(x1 - pad, y0 + pad), (x0 + pad, y1 - pad)], fill=cross_col, width=cross_w)

    if grid_every > 0:
        major_col_vertical = (210, 45, 45)
        major_col_horizontal = (34, 155, 65)

        for c in range(grid_every, cols + 1, grid_every):
            x = margin_left + c * cell_px
            draw.line([(x, margin_top), (x, margin_top + grid_h)], fill=major_col_vertical, width=2)

            label = str(c)
            draw_text_with_font(label, x, col_label_y_top, fnt=font, fill=major_col_vertical, center=True)
            draw_text_with_font(
                label, x, margin_top + grid_h + margin_bottom / 2, fnt=font, fill=major_col_vertical, center=True
            )

        num_major_rows = rows // grid_every
        for step in range(1, num_major_rows + 1):
            offset_from_bottom = step * grid_every
            if craft == "cross_stitch":
                r_idx = offset_from_bottom
                y = margin_top + r_idx * cell_px
            else:
                r_idx = rows - offset_from_bottom
                y = margin_top + r_idx * cell_px

            draw.line([(margin_left, y), (margin_left + grid_w, y)], fill=major_col_horizontal, width=2)

            label = str(offset_from_bottom)
            draw_text_with_font(label, margin_left / 2, y, fnt=font, fill=major_col_horizontal, center=True)
            draw_text_with_font(
                label, margin_left + grid_w + margin_right / 2, y, fnt=font, fill=major_col_horizontal, center=True
            )

    chart.save(out_chart_jpg, format="JPEG", quality=95, subsampling=0, optimize=True)
    print(
        f"Generated {cols}x{rows} [{craft}, {color_mode}, {len(pal)} cols, {num_key_rows} key rows] "
        f"-> {out_chart_jpg}, {out_text_txt}, {out_csv_path}"
    )
    print("Palette RGB:", pal)
    print("Stitch counts:", dict(zip(symbols, counts)))
    return color_grid


def parse_args() -> argparse.Namespace:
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
        "-w", "--width", "--width-stitches",
        dest="width_stitches",
        type=int,
        default=80,
        help="Pattern width in stitches (default: 80)",
    )
    parser.add_argument(
        "-n", "--colors", "--num-colors",
        dest="num_colors",
        type=int,
        default=6,
        help="Maximum palette colours in palette mode (default: 6)",
    )
    parser.add_argument(
        "-c", "--craft",
        type=str,
        choices=["knit", "single_crochet", "cross_stitch"],
        default="knit",
        help="Craft mode: knit, single_crochet, or cross_stitch (default: knit)",
    )
    parser.add_argument(
        "-o", "--output", "--out-jpg",
        dest="out_chart_jpg",
        type=str,
        default=None,
        help="Output chart JPG path (default: <input_stem>_detailed_swatch.jpg)",
    )
    parser.add_argument(
        "--mode", "--color-mode",
        dest="color_mode",
        type=str,
        choices=["palette", "bw"],
        default="palette",
        help="Colour mode: palette or bw (default: palette)",
    )
    parser.add_argument(
        "--aspect-ratio",
        dest="stitch_aspect_ratio",
        type=float,
        default=1.0,
        help="Override stitch row-to-column aspect ratio (default: 1.0)",
    )
    parser.add_argument(
        "--cell-px",
        type=int,
        default=24,
        help="Pixel size per stitch cell in the chart (default: 24)",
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out_jpg = args.out_chart_jpg or default_chart_jpg_for_input(args.input_path)
    out_txt = default_text_txt_for_input(args.input_path)
    out_csv = default_csv_for_input(args.input_path)
    build_detailed_swatch_mask(
        input_path=args.input_path,
        width_stitches=args.width_stitches,
        craft=args.craft,
        stitch_aspect_ratio=args.stitch_aspect_ratio,
        color_mode=args.color_mode,
        num_colors=args.num_colors,
        cell_px=args.cell_px,
        grid_every=args.grid_every,
        draw_crosses=True,
        out_chart_jpg=out_jpg,
        out_text_txt=out_txt,
        out_csv_path=out_csv,
        show_thumbnail=not args.no_thumbnail,
    )
