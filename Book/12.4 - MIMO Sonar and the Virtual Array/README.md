# 12.4 MIMO Sonar and the Virtual Array

Code and data of chapter 12.4 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 2 min on one core.

## Scripts

- `code/paper_figures.py`: Book-style replot of the emitter layout of Kerstens, Laurijssen and Steckel, "An optimized planar MIMO array approach to in-air synthetic aperture sonar", IEEE Sensors Letters 3(11), 2019, Fig. 2 (the table of the eight positions found by the genetic algorithm, in mm, and the drawing of the transducers in squares of 28.7 mm). Writes figures/mimo2019_layout.pdf from the numbers of that table.
- `code/make_figures.py`: Figures and numbers for book note 8.4, "MIMO Sonar and the Virtual Array". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/mic_coordinates.mat`
