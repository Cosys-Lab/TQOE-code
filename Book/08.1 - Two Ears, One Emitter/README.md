# 08.1 Two Ears, One Emitter

Code and data of chapter 08.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book chapter 8.1, "Two Ears, One Emitter". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/mic_coordinates.mat`
- `data/mmicr_head.npz`
- `data/pdisc_ears.npz`

## Not in this release

- `code/prepare_data.py`: needs a source outside the book (FileNotFoundError)
