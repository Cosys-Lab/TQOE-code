# 05.2 Fluttering Wings, Fluttering Echoes

Code and data of chapter 05.2 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/moth_frames.py`: Six frames of a flapping moth, from the short high-speed video on the YouTube channel of Cosys-Lab (https://www.youtube.com/shorts/Caobd-xrKZU, Jan's own video, file 20190910-170916). The frames in data/moth_frames/ were cut from the video with ffmpeg at 0.5, 1.5, 2.0, 3.0, 4.5 and 6.5 s and cropped around the moth (crop=600:520:40:180), Jan's review of 5.2, 2026-11-24. Writes figures/moth_frames.pdf.
- `code/make_figures.py`: Figures for the draft note Fluttering Echoes, from the model in flutter.py. Writes into figures/.
- `code/flutter.py` (module): A 2D model of a fluttering insect: a flat wing hinged at a weakly reflecting body, flapping sinusoidally.

## Data

- `data/moth_frames/frame_1.jpg`
- `data/moth_frames/frame_2.jpg`
- `data/moth_frames/frame_3.jpg`
- `data/moth_frames/frame_4.jpg`
- `data/moth_frames/frame_5.jpg`
- `data/moth_frames/frame_6.jpg`
