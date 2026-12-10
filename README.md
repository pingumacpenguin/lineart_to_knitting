# `lineart_to_knitting.py`

Convert line-art, pixel art, or multi-colour images into ready-to-stitch **knitting**, **single crochet**, or **cross-stitch**, **intarsia** charts, complete with row-by-row run-length instructions and machine-readable stitch grids.

---

## Features

* **Multi-Craft Gauge & Aspect Ratio Support:** Built-in presets for `knit`, `single_crochet`, and `cross_stitch`, plus custom `--aspect-ratio` overrides so chart proportions match real-world stitch gauge.
* **Flexible Palette Engine:**
  * Automatic chroma-aware colour extraction for multi-colour artwork (`--mode palette`).
  * High-contrast monochrome/line-art mode (`--mode bw`).
  * Custom inline palettes (`--palette`) using RGB triples or `#RRGGBB` hex codes.
  * Reusable yarn-stash JSON files (`--palette-json`) with custom shade names (`--named-stitches`).
* **High-Readability Visual Chart (`_detailed_swatch.jpg`):**
  * Top-left colour swatch key showing palette indices, shade names, stitch counts, and percentage coverage.
  * Top-right scaled pattern preview thumbnail (toggleable via `--no-thumbnail`).
  * Configurable major/minor counting grid lines (`--grid-every`), cell pixel resolution (`--cell-px`), and optional diagonal cell cross marks (`--no-crosses`).
* **Multiple Output Formats:** Generates an annotated chart image (`.jpg`), human-readable row-by-row knitting/crochet instructions (`.txt`), and a raw stitch-index matrix (`.csv`).

---

## Requirements

* **Python 3.8+**
* **Pillow (PIL)** and **NumPy**

Install dependencies via `pip`:

```bash
pip install pillow numpy
```

---

## Quick Start

Generate a default 80-stitch-wide knitting chart from an input image:

```bash
python3 lineart_to_knitting.py RedFox1.jpg
```

Generate a chart using a custom named yarn-stash JSON file without cell cross marks:

```bash
python3 lineart_to_knitting.py RedFox1.jpg \
  --palette-json fox_yarn5.json \
  --named-stitches \
  --no-crosses
```

---

## CLI Reference

```text
usage: lineart_to_knitting.py [-h] [-w WIDTH_STITCHES] [-n NUM_COLORS]
                              [--palette PALETTE] [--palette-json PALETTE_JSON]
                              [--named-stitches]
                              [-c {knit,single_crochet,cross_stitch}]
                              [-o OUT_CHART_JPG] [--mode {palette,bw}]
                              [--aspect-ratio STITCH_ASPECT_RATIO]
                              [--cell-px CELL_PX] [--grid-every GRID_EVERY]
                              [--no-thumbnail] [--no-crosses]
                              [input_path]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `input_path` | `image_dde174.jpg` | Path to the source image (`.jpg`, `.png`, `.webp`, etc.). |
| `-w`, `--width`, `--width-stitches` | `80` | Target pattern width in stitches. Height is calculated automatically from the source aspect ratio and stitch aspect ratio. |
| `-n`, `--colors`, `--num-colors` | `6` | Maximum number of colours to extract automatically when `--palette` and `--palette-json` are not specified. |
| `--palette` | `None` | Inline custom palette as semicolon/comma-separated RGB triples (`'250,250,250; 224,78,24'`) or hex codes (`'#FAFAFA,#E04E18'`). |
| `--palette-json` | `None` | Path to a JSON file defining custom RGB/hex colours and optional shade names. |
| `--named-stitches` | `False` | Use shade names from `--palette-json` in the `.txt` row run-length instructions instead of numeric indices. |
| `-c`, `--craft` | `knit` | Craft mode preset: `knit`, `single_crochet`, or `cross_stitch`. |
| `-o`, `--output`, `--out-jpg` | `<stem>_detailed_swatch.jpg` | Output file path for the rendered chart image. |
| `--mode`, `--color-mode` | `palette` | Automatic quantization mode (`palette` for multi-colour, `bw` for two-tone black-and-white). |
| `--aspect-ratio` | Craft default (`0.80` for `knit`) | Override the stitch height-to-width aspect ratio. |
| `--cell-px` | `24` | Base pixel width of each stitch cell in the rendered JPG chart. |
| `--grid-every` | `10` | Interval (in stitches/rows) for major coloured counting lines and axis labels. |
| `--no-thumbnail` | `False` | Omit the scaled pattern preview thumbnail in the top-right header. |
| `--no-crosses` | `False` | Omit the diagonal `X` overlay inside individual stitch cells. |

---

## How Colour Mapping & Palette Quantization Work

Converting a continuous-tone or anti-aliased image into a discrete yarn chart happens in three stages: **resampling**, **palette resolution**, and **nearest-colour pixel mapping**.

### 1. Gauge-Aware Resampling
Before any colours are mapped, the source image is resized to the target stitch grid dimensions:
* **Width ($W_{\text{stitches}}$):** Taken directly from `-w / --width` (default `80`).
* **Height ($H_{\text{stitches}}$):** Calculated from the source image's pixel aspect ratio divided by the stitch aspect ratio ($\text{aspect\_ratio}$):
  $$H_{\text{stitches}} = \text{round}\left(W_{\text{stitches}} \times \frac{H_{\text{image}}}{W_{\text{image}}} \div \text{aspect\_ratio}\right)$$
* For example, because a typical stockinette knit stitch is wider than it is tall ($\text{aspect\_ratio} = 0.80$), the grid requires *more* vertical rows than a square `1.00` cross-stitch grid to keep the finished knitted motif visually undistorted.

### 2. Palette Resolution Modes
The script determines the target yarn palette in one of three ways, evaluated in priority order:

#### A. Custom Stash / Inline Palettes (`--palette-json` or `--palette`)
When a custom palette is supplied, automatic colour extraction is bypassed completely:
* **Exact Index Preservation:** Colours are indexed `0, 1, 2, ...` in the exact order they appear in your JSON array or `--palette` string. Keeping your base background colour at index `0` ensures consistent stitch numbering across iterations.
* **Flexible Input Formats:** Both `[R, G, B]` integer arrays and `#RRGGBB` hex strings are normalized internally to 8-bit `(R, G, B)` tuples (`0–255`).
* **Zero Palette Drift:** Even if an entry in your JSON file receives `0` stitches in a particular image, its index position is preserved in the legend and grid.

#### B. Automatic Chroma-Aware Extraction (`--mode palette`, default)
When no custom palette is provided, the script extracts up to `-n / --num-colors` representative colours from the resampled image:
* Standard median-cut or k-means quantization often drops small, high-saturation details (like eyes, noses, or thin outlines) in favour of subtle background gradients.
* **Chroma-Aware Selection** weights colour candidates by both pixel frequency and colourfulness (chroma/saturation distance from neutral greys), ensuring vibrant accent colours and dark outlines survive reduction alongside dominant background tones.

#### C. Monochrome Line-Art Mode (`--mode bw`)
Designed for clean line drawings, text, or two-colour stranded colourwork (fair isle / intarsia), mapping light background pixels to index `0` and dark ink pixels to index `1`.

### 3. Nearest-Neighbour RGB Euclidean Mapping
Once the final palette $P = \{C_0, C_1, \dots, C_{k-1}\}$ is established, every cell $(x, y)$ in the resampled stitch grid with colour $I(x, y) = (R, G, B)$ is assigned to the closest palette colour index $i$ by minimizing squared Euclidean distance in RGB space:

$$d^2(I, C_i) = (R - R_i)^2 + (G - G_i)^2 + (B - B_i)^2$$

$$\text{index}(x, y) = \arg\min_{i} \, d^2(I(x, y), C_i)$$

#### Practical Implications for Tuning Palettes
* **Anti-aliased Edges & Shading Transitions:** In artwork with soft edges between a light colour (e.g., `Cream [250, 250, 250]`) and a mid-tone (e.g., `Fox Rust [224, 78, 24]`), intermediate border pixels have RGB values halfway between the two.
  * With a **3-colour palette**, those transition pixels snap sharply to whichever endpoint is closer in RGB space.
  * Adding a **light highlight shade** (e.g., `Warm Peach [242, 166, 128]`) captures those intermediate edge pixels, softening curves and anti-aliased borders.
  * Adding a **deep shadow shade** (e.g., `Deep Russet [156, 46, 18]`) captures darker shaded regions without affecting the bright background boundary.
* **Controlling Shade Coverage:** Moving a palette entry's RGB values closer to a dominant neighbour increases the number of pixels whose minimum $d^2$ falls into that bucket; moving it farther away tightens its coverage to only the strongest highlights or deepest shadows.

---

## Custom JSON Palette Format (`--palette-json`)

Create a `.json` file describing your yarn stash. Each colour object requires an `"rgb"` array (or `"hex"` string) and an optional `"name"` label:

```json
{
  "name": "Fox Yarn Palette (5-Colour Full Shading)",
  "colors": [
    { "name": "Cream", "rgb": [250, 250, 250] },
    { "name": "Fox Rust", "rgb": [224, 78, 24] },
    { "name": "Charcoal", "rgb": [32, 32, 32] },
    { "name": "Warm Peach", "rgb": [242, 166, 128] },
    { "name": "Deep Russet", "rgb": [156, 46, 18] }
  ]
}
```

* When `--named-stitches` is passed, the `.txt` pattern file outputs human-readable colour names (e.g., `12 Cream, 6 Fox Rust, 4 Deep Russet`) instead of numeric codes (`12x0, 6x1, 4x4`).
* The chart's top-left swatch key automatically displays `[index] Name`, total stitch count, and percentage share for every colour in the JSON file.

---

## Output Files

Running the script on `<input>.jpg` produces three synchronized files:

1. **`<input>_detailed_swatch.jpg` (Visual Chart)**
   * **Header:** Swatch legend with RGB colour boxes, index numbers, names, stitch counts, and percentages on the left; scaled pattern preview on the right.
   * **Grid:** Numbered rows and columns (counted from bottom-right / bottom-left knitting conventions) with major guide lines every `--grid-every` stitches.
2. **`<input>_swatch_pattern.txt` (Written Row Instructions)**
   * Contains pattern metadata, full colour legend with RGB values and stitch totals, and row-by-row run-length encoded (RLE) stitch sequences.
3. **`<input>_swatch_grid.csv` (Raw Stitch Matrix)**
   * A comma-separated grid of integer colour indices (`0` to `k-1`) matching the exact row and column dimensions of the chart—ideal for importing into spreadsheets or custom stitch-tracking tools.

---

## Example Workflows

### Fine-Tuning Chart Proportions & Counting Grids
Switch to square cells (`1.0` aspect ratio) with major counting lines every 5 stitches:
```bash
python3 lineart_to_knitting.py RedFox1.jpg \
  --palette-json fox_yarn5.json \
  --named-stitches \
  --no-crosses \
  --aspect-ratio 1.0 \
  --grid-every 5
```

### Inline Hex Palette Without a JSON File
Quickly test a 3-colour palette directly from the command line:
```bash
python3 lineart_to_knitting.py RedFox1.jpg \
  --palette "#FAFAFA,#E04E18,#202020" \
  --no-crosses
```

### Cross-Stitch Chart with High-Resolution Cells
```bash
python3 lineart_to_knitting.py RedFox1.jpg \
  --craft cross_stitch \
  --colors 8 \
  --cell-px 32 \
  --output RedFox1_cross_stitch.jpg
```
