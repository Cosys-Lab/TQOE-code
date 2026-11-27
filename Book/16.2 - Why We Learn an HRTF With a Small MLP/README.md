# 16.2 Learning the Ears of a Bat

Code and data of chapter 16.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_head.py`: Figure: the head of Phyllostomus discolor with its coordinate systems.
- `code/make_figures.py`: Figures for the explanation, from results/fits_*.npz (run_fits.py) and the HRTF itself. Writes into figures/.
- `code/sphere.py` (module): Real spherical harmonics and an exact quadrature grid on the sphere.

## Data

- `data/hrtf_run_table.tex`
- `data/pdisc_landmarks.json`
- `data/pdisc_left_ertf_meshes.npz`
- `data/Phyllostomus_discolor.stl`

## Not in this release

- `code/run_fits.py`: fails: ModuleNotFoundError
- `code/sh_bandwidth.py`: needs a source outside the book (IndexError)
