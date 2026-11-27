# 15.1 Simulating Echoes

Code and data of chapter 15.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 17.1, "Simulating Echoes". Writes figures/*.pdf and figures/numbers.tex.
- `code/echosim.py` (module): echosim: the small echo simulator of the PEBM book (book note 17.1, "Simulating Echoes").

## Data

- `data/ertis_hall_profile.npz`
- `data/mic_coordinates.mat`

## Not in this release

- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
