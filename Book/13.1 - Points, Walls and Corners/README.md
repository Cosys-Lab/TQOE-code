# 13.1 Points, Walls and Corners

Code and data of chapter 13.1 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures for note 2 (points, walls, corners, corridors), from the 2D echo model in sim2d.py. Writes into figures/.
- `code/sim2d.py` (module): A minimal 2D echo model: which echoes a sonar at position t receives from points, walls, corners and cylinders.
