# A simple lineart_to_knitting script. 

Purpose: Create a knitting or cross stitch pattern from a simple line art picture. 

Note: Keep the art simple, as the resolution of a knitted or cross stitched swatch is relatively low and you have a limited 
      colour palette since each colour is a different thread and needle. 

Example: Creates a swatch called Tux2_detailed_swatch.jpg from the Tux2.jpg included in this repo. 

$ python3 lineart_to_knitting.py Tux2.png 

Generated 80x104 [knit, palette, 6 cols, 3 key rows] -> Tux2_detailed_swatch.jpg, Tux2_swatch_pattern.txt, Tux2_swatch_grid.csv
Palette RGB: [(250, 250, 250), (32, 32, 32), (240, 240, 240), (79, 79, 79), (147, 147, 147), (198, 198, 198)]
Stitch counts: {'0': 2139, '1': 917, '2': 4297, '3': 318, '4': 308, '5': 341}


Usage... subject to changes...

$ python3 lineart_to_knitting.py --help
usage: lineart_to_knitting.py [-h] [-w WIDTH_STITCHES] [-n NUM_COLORS] [-c {knit,single_crochet,cross_stitch}] [-o OUT_CHART_JPG] [--mode {palette,bw}] [--aspect-ratio STITCH_ASPECT_RATIO]
                              [--cell-px CELL_PX] [--grid-every GRID_EVERY]
                              [input_path]

Convert line-art or multi-colour images into knitting, crochet, or cross-stitch charts.

positional arguments:

  input_path            Path to input image file (default: image_dde174.jpg)

options:

  -h, --help            show this help message and exit
  
  -w WIDTH_STITCHES, --width WIDTH_STITCHES, --width-stitches WIDTH_STITCHES
                        Pattern width in stitches (default: 80)
  
  -n NUM_COLORS, --colors NUM_COLORS, --num-colors NUM_COLORS
                        Maximum palette colours in palette mode (default: 6)
  
  -c {knit,single_crochet,cross_stitch}, --craft {knit,single_crochet,cross_stitch}
                        Craft mode: knit, single_crochet, or cross_stitch (default: knit)
  
  -o OUT_CHART_JPG, --output OUT_CHART_JPG, --out-jpg OUT_CHART_JPG
                        Output chart JPG path (default: detailed_swatch.jpg)
  
  --mode {palette,bw}, --color-mode {palette,bw}
                        Colour mode: palette or bw (default: palette)
  
  --aspect-ratio STITCH_ASPECT_RATIO
                        Override stitch row-to-column aspect ratio (default: 1.0)
  
  --cell-px CELL_PX     Pixel size per stitch cell in the chart (default: 24)
 
  
  --grid-every GRID_EVERY   Draw major red counting grid line every N stitches/rows (default: 10)

                        
                        
