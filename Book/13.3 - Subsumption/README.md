# 13.3 Subsumption: Layered Behaviors From Sonar

Code and data of chapter 13.3 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 1 min on one core.

## Scripts

- `code/make_figures.py`: Figures and numbers for book note 14.3, "Subsumption: Layered Behaviors From Sonar". Writes figures/*.pdf and figures/numbers.tex.

## Data

- `data/mic_coordinates.mat`
- `data/robot_2016/map_crop.npz`
- `data/robot_2016/trajectory_info_20160916-151607`
- `data/robot_2016/trajectory_info_20160916-152027`
- `data/robot_2016/trajectory_info_20160916-153343`
- `data/robot_2016/trajectory_info_20160916-154012`
- `data/robot_2016/V3_Gang_Bureau.yaml`

## Not in this release

- `code/import_robot_data.py`: needs a source outside the book (FileNotFoundError)
- `code/rework_paper_figures.py`: needs a source outside the book (FileNotFoundError)
