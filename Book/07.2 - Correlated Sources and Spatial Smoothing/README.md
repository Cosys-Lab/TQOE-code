# 07.2 Correlated Sources and Spatial Smoothing

Code and data of chapter 07.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book chapter 10.3 (published as note 13), "Correlated Sources and Spatial Smoothing". Writes figures/*.pdf and figures/numbers.tex.
- `code/subarrays.py` (module): Four shifted windows on a regular 8 x 8 array and on the real eRTIS layout, and their contents stacked: the requirement of spatial smoothing. Moved here from chapter 7.1 (its code/make_figures.py, fig_subarrays) in Jan's review round 7.2 v3, when the spatial smoothing sections moved from 7.1 to 7.2. Writes figures/subarrays.pdf.

## Data

- `data/mic_coordinates.mat`
