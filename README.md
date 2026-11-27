# The Questions of an Echolocator: code and data

Code and data of the book *The Questions of an Echolocator: In-Air Sonar in Bats and Machines* by Jan Steckel
(Cosys-Lab, University of Antwerp). Each figure in the book that shows a result is computed by a script, and the
numbers in its text come from the same scripts. This repository holds those scripts and their data, chapter by
chapter, so that a figure can be recomputed, a parameter changed, and the result seen.

## Layout

    common/                 shared plot style (plotstyle.py, the parula color map), LAEAP maps (laeap.py), frames
    Book/<chapter>/code/    the scripts of a chapter, run from this folder
    Book/<chapter>/data/    its data: measurements, array layouts, head-related transfer functions, ...
    Book/<chapter>/figures/ written by the scripts: the figures (PDF) and numbers.tex, the numbers of the text
    Book/<chapter>/results/ caches the scripts write (some ship, so that a slow simulation is not needed)
    Book/photos/library/    the few photos that scripts place next to a plot
    release.json            the chapters, the scripts to run in each, and their order
    run_all.py              runs them all

The folder names carry the chapter positions of the book (`06.3 - Delay-and-Sum` is chapter 6.3). Each chapter
has a README with its scripts and data.

## Running

Python 3.11 or newer:

    pip install -r requirements.txt
    python run_all.py --list          the chapters and their run times
    python run_all.py 6.3             one chapter
    python run_all.py --jobs 4        everything, four chapters at a time

or run one script in its folder, e.g. `cd "Book/06.3 - Delay-and-Sum/code"` and `python make_figures.py`. The whole
book takes about an hour on one core. A few chapters simulate for several minutes.

## What is not here

Some figures of the book are reproduced or reworked from published papers, and some scripts prepared a chapter's
data once from a larger raw dataset. These are not in this release, as their sources cannot be redistributed
here. `EXCLUDED.md` lists them, and each chapter's README says what is left out.

## Licence

The code is licensed under the MIT License (`LICENSE`), the data under CC BY 4.0 (`LICENSE-DATA.md`). When you
use them, please cite the book (`CITATION.cff`).
