# 01.2 The RTIS Family: the Sensors of This Book

Code and data of chapter 01.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/paper_figures.py`: Book-style rework of Fig. 6 of Laurijssen et al., "HiRIS: an airborne sonar sensor with a 1024 channel microphone array for in-air acoustic imaging", IEEE Access, 2024 (CC BY 4.0). Writes figures/hiris_measured.pdf.
- `code/make_figures.py`: Figures and numbers for book note 1.2, "The RTIS Family: the Sensors of This Book". Writes figures/*.pdf and figures/numbers.tex.
- `code/rtis.py` (module): Sensor constants and microphone layouts of the RTIS family, as fixed by book note 1.2.

## Data

- `data/hiris_bmode.npz`
- `data/hiris_psf_das.png`
- `data/hiris_psf_mvdr.png`
- `data/mic_coordinates.mat`
