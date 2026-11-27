# 14.4 Have I Been Here Before? Data Association and Loop Closure With Sonar

Code and data of chapter 14.4 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/real_hall_figure.py`: Figure real_hall.pdf of book note 14.4: the real recording of BatSLAM 2.0 in a university hall (Fig. 10 of the paper).
- `code/make_figures.py`: Figures and numbers for book note 15.4, "Have I Been Here Before? Data Association and Loop Closure With Sonar". Writes figures/*.pdf, figures/numbers.tex.
- `code/sim.py` (module): A small 2D sonar world for book note 15.4: a ring of corridors, a robot that drives laps through it, the echoes it receives, and the local views that it compares to recognize places.

## Data

- `data/batslam2_full_r3.npz`
- `data/batslam2_full_r3_summary.json`
- `data/batslam2_naive_r3.npz`
- `data/batslam2_naive_r3_summary.json`
- `data/batslam2_numbers.tex`
- `data/batslam2_tab_ablation.tex`
- `data/batslam2_tab_ablation_hard.tex`
- `data/mic_coordinates.mat`
- `data/rtisslam3d_numbers.json`
- `data/rtisslam_real_forest_numbers.json`

## Not in this release

- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
