# 19.1 Bats Use Acoustic Mirrors

Code and data of chapter 19.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 16.2, "Bats Use Acoustic Mirrors". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/geipel2019_flightpaths.npz`
- `data/mic_coordinates.mat`

## Not in this release

- `code/extract_geipel_data.py`: needs a source outside the book (StopIteration)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
