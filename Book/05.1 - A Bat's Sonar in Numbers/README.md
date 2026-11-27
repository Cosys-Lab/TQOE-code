# 05.1 A Bat's Sonar in Numbers

Code and data of chapter 05.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 11.1, "A Bat's Sonar in Numbers". Writes figures/*.pdf and figures/numbers.tex.
- `code/bats.py` (module): The bat numbers of book note 11.1, each with its source. Nothing in this file is invented.
- `code/rtis.py` (module): Sensor constants and microphone layouts of the RTIS family, as fixed by book note 1.2.

## Data

- `data/ertf_species.toml`
- `data/ertf_table_meshes.tex`
- `data/mic_coordinates.mat`

## Not in this release

- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
