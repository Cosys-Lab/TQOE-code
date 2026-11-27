"""Digitize the two Welch PSD curves of Jan's figure (data/jan_pdm_psd_figure.png, panels e and f):
f) the raw 1-bit PDM stream of an eRTIS microphone at 4.5 MHz, e) the same after the 100 kHz low-pass.
Axes calibrated on the plot frames (pixel rows/columns of the frame lines). Writes results/jan_psd.npz."""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
# panel: (x0 px, x1 px, f0 MHz, f1 MHz, y_top px, y_bottom px, dB top, dB bottom)
PANELS = {"filtered": (174.5, 863.5, 0.0, 0.5, 64.5, 353.5, -80.0, -160.0),
          "raw": (978.5, 1662.5, 0.0, 0.5, 67.5, 354.5, -70.0, -120.0)}


def main():
    im = np.asarray(Image.open(HERE / "data" / "jan_pdm_psd_figure.png").convert("RGB")).astype(int)
    blue = (im[..., 2] > 150) & (im[..., 0] < 80) & (im[..., 1] > 60) & (im[..., 1] < 160)
    out = {}
    for name, (x0, x1, f0, f1, yt, yb, dt, db) in PANELS.items():
        f, p = [], []
        for x in range(int(np.ceil(x0)) + 1, int(x1)):
            ys = np.where(blue[int(yt):int(yb) + 1, x])[0]
            if len(ys):
                y = ys.mean() + int(yt)
                f.append(f0 + (x - x0) / (x1 - x0) * (f1 - f0))
                p.append(dt + (y - yt) / (yb - yt) * (db - dt))
        out[name + "_f"] = np.array(f) * 1e6
        out[name + "_db"] = np.array(p)
    np.savez(HERE / "results" / "jan_psd.npz", **out)
    for name in PANELS:
        f, p = out[name + "_f"], out[name + "_db"]
        print(name, len(f), "points;", " ".join(f"{fk/1e3:.0f}k:{p[np.argmin(abs(f-fk))]:.1f}" for fk in
                                                 [20e3, 50e3, 100e3, 120e3, 200e3, 300e3, 400e3, 495e3]))


if __name__ == "__main__":
    main()
