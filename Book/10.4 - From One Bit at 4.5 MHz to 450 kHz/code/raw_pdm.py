"""The real eRTIS PDM streams (data/pdm_noise_2026-10-31: 32 x SPH0641LU4H-1, 4.5 MHz, 2 s, emitter off).

1. Spectrum of the raw 1-bit streams (bits as +-1/2, as in the note), per channel and averaged; stationarity (first vs
   second second); left vs right microphone of each stereo pair (bits 0-15 vs 16-31).
2. The decimators applied to the real bit streams, down to 450 kHz: CIC1..5 (integer, wrap-around, as on an FPGA),
   CIC5 + 31-tap compensator, the 512-tap FIR of rtisdev, Butterworth 4 and 6. Output spectra and in-band noise.
Writes results/raw_psd.npz, results/raw_decim.npz and results/raw.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import analysis as A  # noqa: E402

DATA = HERE / "data" / "pdm_noise_2026-10-31" / "pdm_emitter_off_2s_uint32.npy"
FS, R, FS_OUT = A.FS, A.R, A.FS_OUT
NPER_IN = 2 ** 14                  # 275 Hz bins at 4.5 MHz
NPER_OUT = 2 ** 12                 # 110 Hz bins at 450 kHz
BAND = (20e3, 80e3)


def channel(w, ch):
    return (((w >> np.uint32(ch)) & np.uint32(1)).astype(np.int8) * 2 - 1)      # +-1 (int8)


def cic(x_pm1, n):
    """Exact CIC_n decimation by R of a +-1 stream: int64 integrators with wrap-around, combs at the low rate.
    -> output in the +-1/2 convention."""
    y = x_pm1.astype(np.int64)
    with np.errstate(over="ignore"):
        for _ in range(n):
            y = np.cumsum(y, dtype=np.int64)
        y = y[R - 1::R]
        for _ in range(n):
            y = np.diff(y, prepend=np.int64(0))
    return 0.5 * y.astype(np.float64) / R ** n


def decimators():
    b512 = signal.firwin(512, A.FC / (FS / 2))
    sos4 = signal.butter(4, A.FC, fs=FS, output="sos")
    sos6 = signal.butter(6, A.FC, fs=FS, output="sos")
    bc, _ = A.compensator(5)
    d = {"none": lambda x: 0.5 * x[::R].astype(np.float64)}         # down-sampling without any filter
    d.update({f"CIC{n}": (lambda x, n=n: cic(x, n)) for n in (1, 2, 3, 4, 5)})
    d["CIC5+FIR31"] = lambda x: signal.lfilter(bc, 1, cic(x, 5))
    d["FIR512"] = lambda x: signal.upfirdn(b512, 0.5 * x.astype(np.float64), down=R)
    d["Butter4"] = lambda x: signal.sosfilt(sos4, 0.5 * x.astype(np.float64))[::R]
    d["Butter6"] = lambda x: signal.sosfilt(sos6, 0.5 * x.astype(np.float64))[::R]
    return d


def filter_responses(f):
    """|H(f)|^2 of every decimator on the input frequency grid f (4.5 MHz)."""
    w = 2 * np.pi * f / FS
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(f == 0, 1.0, np.sin(w * R / 2) / (R * np.sin(w / 2)))
    for n in (1, 2, 3, 4, 5):
        out[f"CIC{n}"] = h ** (2 * n)
    bc, _ = A.compensator(5)
    _, hc = signal.freqz(bc, 1, worN=np.minimum(f, FS_OUT / 2), fs=FS_OUT)
    out["CIC5+FIR31"] = out["CIC5"] * np.abs(hc) ** 2
    _, h = signal.freqz(signal.firwin(512, A.FC / (FS / 2)), 1, worN=f, fs=FS)
    out["FIR512"] = np.abs(h) ** 2
    for n in (4, 6):
        _, h = signal.sosfreqz(signal.butter(n, A.FC, fs=FS, output="sos"), worN=f, fs=FS)
        out[f"Butter{n}"] = np.abs(h) ** 2
    return out


def main(channels=range(32)):
    w = np.load(DATA, mmap_mode="r")
    w = np.asarray(w)
    n = len(w)
    res = dict(n_samples=int(n), duration_s=n / FS)
    P, P1, P2 = [], [], []
    dec = decimators()
    out = {k: [] for k in dec}
    ones = []
    for ch in channels:
        x = channel(w, ch)
        ones.append(float((x > 0).mean()))
        xs = 0.5 * x.astype(np.float32)
        f, p = signal.welch(xs, fs=FS, nperseg=NPER_IN)
        P.append(p)
        h = n // 2
        P1.append(signal.welch(xs[:h], fs=FS, nperseg=NPER_IN)[1])
        P2.append(signal.welch(xs[h:], fs=FS, nperseg=NPER_IN)[1])
        for k, fn in dec.items():
            y = fn(x)[64:]                                           # drop the start-up transient
            fo, po = signal.welch(y, fs=FS_OUT, nperseg=NPER_OUT)
            out[k].append(po)
        print("channel", ch, "done", flush=True)
    P, P1, P2 = map(np.array, (P, P1, P2))
    np.savez(HERE / "results" / "raw_psd.npz", f=f, P=P, P1=P1, P2=P2, channels=np.array(list(channels)))
    np.savez(HERE / "results" / "raw_decim.npz", f_out=fo, **{k: np.array(v) for k, v in out.items()})
    Pm = P.mean(0)
    db = lambda v: float(10 * np.log10(v))
    at = lambda fk: db(Pm[np.argmin(abs(f - fk))])
    band = (f >= BAND[0]) & (f <= BAND[1])
    res.update(ones_fraction=[min(ones), max(ones)], total_power=float(np.trapezoid(Pm, f)),
               inband_floor_db=db(np.median(Pm[band])),
               psd_db={f"{int(fk / 1e3)}k": at(fk) for fk in (10e3, 20e3, 50e3, 85e3, 100e3, 120e3, 150e3, 200e3, 300e3,
                                                             500e3, 1e6, 1.5e6, 2e6, 2.2e6)},
               stationarity_db=float(np.max(np.abs(10 * np.log10(P1.mean(0) / P2.mean(0))[f < 2e6]))),
               left_right_db=float(np.median(10 * np.log10(P[:16].mean(0) / P[16:].mean(0))[f < 2e6])),
               channel_spread_inband_db=float(np.ptp([db(np.median(p[band])) for p in P])))
    # slope of the rise (dB per decade) between 150 and 400 kHz
    m = (f > 150e3) & (f < 400e3)
    res["slope_db_per_decade_150_400k"] = float(np.polyfit(np.log10(f[m]), 10 * np.log10(Pm[m]), 1)[0])
    bo = (fo >= BAND[0]) & (fo <= BAND[1])
    H2 = filter_responses(f)
    for k, v in out.items():
        pm = np.mean(v, 0)
        res[k] = dict(inband_power_db=db(np.trapezoid(pm[bo], fo[bo])), psd_50k_db=db(pm[np.argmin(abs(fo - 50e3))]),
                      psd_30k_db=db(pm[np.argmin(abs(fo - 30e3))]),
                      out_100_225_db=db(np.trapezoid(pm[fo >= 100e3], fo[fo >= 100e3])))
        if k in H2:                       # what the same filter passes in the band without any folding (measured input)
            direct = np.trapezoid((Pm * H2[k])[band], f[band])
            res[k].update(direct_inband_db=db(direct), rise_db=res[k]["inband_power_db"] - db(direct))
    res["raw_inband_power_db"] = db(np.trapezoid(Pm[band], f[band]))
    res["raw_psd_30k_db"] = db(np.median(Pm[(f > 25e3) & (f < 30e3)]))
    (HERE / "results" / "raw.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(range(int(sys.argv[1]))) if len(sys.argv) > 1 else main()
