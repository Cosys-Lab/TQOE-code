# 07.1 Beyond Delay-and-Sum

Code and data of chapter 07.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 2 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for the draft "Beyond Delay-and-Sum" (high-resolution beamforming for one sonar ping).
- `code/hires.py` (module): High-resolution beamforming for a single sonar ping: DAS, MVDR (Capon) and MUSIC, with and without forward-backward spatial smoothing (FBSS), on a dense uniform linear array.

## Data

- `data/mic_coordinates.mat`
