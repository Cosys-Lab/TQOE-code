# 15.2 Ray Tracing Real Geometry

Code and data of chapter 15.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/raytrace.py`: raytrace: the small acoustic ray tracer of book note 17.2, "Ray Tracing Real Geometry".
- `code/make_figures.py`: Figures and numbers for book note 17.2, "Ray Tracing Real Geometry". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/hrtf_pdisc.npz`
- `data/mic_coordinates.mat`

## Not in this release

- `code/render_pdisc.py`: needs a source outside the book (IndexError)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
