# 07.3 Multiplying Instead of Adding

Code and data of chapter 07.3 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for the DMAS draft. Writes figures/ (setup.pdf, images.pdf, cuts.pdf, numbers.tex) and caches the simulated images in results/images.npz.
- `code/sim.py` (module): A 2D eRTIS-like simulation in the horizontal plane, and four beamformers: DAS, DMAS2, DMAS3 and DMAS3 x CF.

## Data

- `data/mic_coordinates.mat`
