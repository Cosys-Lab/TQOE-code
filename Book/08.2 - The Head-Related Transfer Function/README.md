# 08.2 The Head-Related Transfer Function

Code and data of chapter 08.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 12.2, "The Head-Related Transfer Function". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/ertf_reduced.npz`
- `data/mic_coordinates.mat`
- `data/sh_order.npz`
- `data/vesterholm.json`

## Not in this release

- `code/extract_ertf.py`: needs a source outside the book (FileNotFoundError)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
