# 08.4 Beam Steering in Nose-Emitting Bats

Code and data of chapter 08.4 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 11.2, "Beam Steering in Nose-Emitting Bats". Writes figures/*.pdf, figures/numbers.tex and figures/apertures.tex.

## Data

- `data/emitters.npz`
- `data/heads.npz`

## Not in this release

- `code/extract_ertf.py`: needs a source outside the book (RuntimeError)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
