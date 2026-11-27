# 04.2 Range or Doppler? Choosing the Call

Code and data of chapter 04.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book chapter 4.2, "Range or Doppler? Choosing the Call". Writes into figures/.
- `code/ambiguity.py` (module): Wideband (scale) ambiguity functions of four calls: a CW tone, a linear FM sweep, a hyperbolic FM sweep (the eRTIS call) and a multisine (a sum of tones with random phases). All calls last 2.5 ms, the duration of the eRTIS call that 4.1 and 4.3 use, and have raised-cosine ramps over 5% of their duration.
