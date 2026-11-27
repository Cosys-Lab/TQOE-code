# 07.6 From Image to Detections, With Their Uncertainty

Code and data of chapter 07.6 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 2 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book chapter 7.6, "From Image to Detections, With Their Uncertainty". Writes figures/ertis.pdf and figures/numbers.tex. The measured errors of figure measerr.pdf are drawn by tro2013.py.

## Data

- `data/mic_coordinates.mat`

## Not in this release

- `code/tro2013.py`: reads material that does not ship: data/tro2013_fig7.npz (from Steckel et al., IEEE T-RO 2013 (not open access))
