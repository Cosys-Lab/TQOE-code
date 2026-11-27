# 13.2 Acoustic Flow

Code and data of chapter 13.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Acoustic flow in 2D: how the echo of a static point moves in sensor space (range r, bearing = azimuth theta) when the sensor moves with forward speed v and turn rate Omega (theta and Omega positive to the left, counterclockwise). The note writes the turn rate as gamma-dot, the rate of the heading (yaw) gamma, the code calls it om, and the heading h. In this docstring, Omega stands for gamma-dot.
