# 08.3 From Spectrum to Direction

Code and data of chapter 08.3 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 12.3, "From Spectrum to Direction". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/mic_coordinates.mat`
- `data/pdisc_ertf.npz`

## Not in this release

- `code/extract_ertf.py`: needs a source outside the book (IndexError)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
