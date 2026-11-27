# 12.3 Sizing an Array

Code and data of chapter 12.3 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 8.3, "Sizing an Array". Writes figures/*.pdf and figures/numbers.tex.
- `code/rtis.py` (module): Sensor constants and microphone layouts of the RTIS family, as fixed by book note 1.2.

## Data

- `data/hiris_psf_bartlett.png`
- `data/hiris_psf_das.png`
- `data/hiris_psf_mvdr.png`
- `data/mic_coordinates.mat`

## Not in this release

- `code/paper_figures.py`: reads material that does not ship: data/tro2013_montecarlo.npz (from Steckel et al., IEEE T-RO 2013 (not open access))
