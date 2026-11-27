"""Six frames of a flapping moth, from the short high-speed video on the YouTube channel of Cosys-Lab
(https://www.youtube.com/shorts/Caobd-xrKZU, Jan's own video, file 20190910-170916). The frames in data/moth_frames/
were cut from the video with ffmpeg at 0.5, 1.5, 2.0, 3.0, 4.5 and 6.5 s and cropped around the moth
(crop=600:520:40:180), Jan's review of 5.2, 2026-11-24. Writes figures/moth_frames.pdf."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import apply  # noqa: E402


def main():
    apply()
    frames = sorted((HERE / "data" / "moth_frames").glob("frame_*.jpg"))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for k, (ax, f) in enumerate(zip(axs.ravel(), frames)):
        ax.imshow(plt.imread(f))
        ax.set_xlim(120, 540); ax.set_ylim(520, 40)     # tighter on the moth (Fable review of Part 2)
        ax.set_axis_off()
        ax.set_title(f"{'abcdef'[k]})", loc="left", fontsize=10)
    fig.savefig(HERE / "figures" / "moth_frames.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
