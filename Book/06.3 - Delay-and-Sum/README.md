# 06.3 Delay-and-Sum: the Standard Imaging Algorithm

Code and data of chapter 06.3 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/arrays2013.py`: Dense, sparse regular and sparse random array over the same extent, in the format of Steckel et al. 2013 (Jan's review of 6.3 v2): per array its layout, the PSF at three single frequencies and the flat-band energy over 20 to 80 kHz.
- `code/grating.py`: eRTIS grating lobes per frequency and why a taper does not lower the broadband sidelobes (Jan's review of 6.3 v1).
- `code/make_figures.py`: Figures and numbers for book note 10.1, "Delay-and-Sum: the Standard Imaging Algorithm". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/mic_coordinates.mat`

## Not in this release

- `code/paper_figures.py`: reads material that does not ship: data/two_poles_measured.npz (digitized from laurijssen2026: licence to check); photo measured_two_poles_angle.pdf (rights); photo measured_two_poles_range.pdf (rights)
