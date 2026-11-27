# 18.2 Learning to Drive From Echoes

Code and data of chapter 18.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book chapter 19.2, "Learning to Drive From Echoes". Writes figures/*.pdf and figures/numbers.tex.
- `code/corridor_sim.py` (module): The simulated corridor world and the layered controller of book note 14.3, copied unchanged from `Book/14.3 - Subsumption/code/make_figures.py` (lines 22 to 427, 2026-11-19) so that 20.2 compares its learned policies with the hand-built layers in exactly the same world. Only this docstring and the cache folder differ.

## Data

- `data/mic_coordinates.mat`

## Not in this release

- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
