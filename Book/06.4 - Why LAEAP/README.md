# 06.4 An Equal-Area Map of the Hemisphere

Code and data of chapter 06.4 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/posing.py`: Remake of the M. microtis posing figure in the book style (Jan, 6.4 v3 review: "remake, so all text is also vectorized, and fits in the colorstyle"). Writes figures/posing.pdf.
- `code/posing_grid.py`: Draw the 30 deg graticule of the book on the three ear-pattern discs of figures/posing_src.png (Jan's review of 6.4).
- `code/make_figures.py`: Figures and numbers for the draft "Why LAEAP?": why sonar images, beam patterns and HRTFs are drawn in the Lambert azimuthal equal-area projection (LAEAP) instead of on a rectangular azimuth/elevation grid.
