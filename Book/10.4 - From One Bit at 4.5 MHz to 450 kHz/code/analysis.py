"""Decimating the eRTIS PDM streams from 4.5 MHz (1 bit) to 450 kHz: CIC, FIR and IIR (Butterworth) compared.

Model of the raw 1-bit stream (one-sided PSD, V^2/Hz, bits +-0.5 as in Jan's figure):
  0 - 0.495 MHz  digitized from Jan's measured Welch PSD (code/digitize_jan.py, panel f): the call and its echoes up
                 to about 120 kHz, then the shaped noise
  (optional, BOX_CALL = True: the call replaced by a flat box from 20 to 80 kHz with the measured in-band power, the
                 shaped noise continued below 120 kHz with its measured slope plus a white floor of FLOOR_DB; off)
  0.495 - 2.25 MHz  a power law S(0.495 MHz) (f / 0.495 MHz)^alpha, with alpha set by Parseval: a +-0.5 bit stream
                  has a total power of exactly 0.25 V^2, so the unmeasured part must hold what the measured part
                  leaves. (An assumption about the shape, not about the level.)
Noise-only stream (Jan, 2026-10-31: "the noise floor in the passband ... is much more telling than comparing it to the
speaker blasting next to the mic"): the call removed, the shaped noise below 120 kHz continued with its measured slope.
The microphone's own analog noise is not in this model; the measured level below 15 kHz (no call energy there) is an
upper bound for it.
Decimation by R = 10: the output PSD at 450 kHz is the sum of the filtered input PSD over all frequencies that fold
onto the same output frequency, S_out(f) = sum_k |H(f_k)|^2 S(f_k), with f_k = |f + k f_out| folded into 0..fs/2.
Writes results/analysis.npz and results/analysis.json.
"""
import json
from pathlib import Path

import numpy as np

if not hasattr(np, "trapezoid"):  # numpy < 2.0
    np.trapezoid = np.trapz
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
FS = 4.5e6
R = 10
FS_OUT = FS / R
BAND = (20e3, 80e3)              # eRTIS call band
FC = 100e3                       # cutoff of the eRTIS PDM low-pass (rtisdev)
DF = 250.0
BOX_CALL = False                 # Jan, 2026-10-31: "maybe make the call a flat box ... or not": kept as an option
F_SHAPED = 120e3                 # below: the measured spectrum is the call, above: the shaped noise
FLOOR_DB = -125.0                # white floor below 120 kHz (assumed)
F = np.arange(0, FS / 2 + DF / 2, DF)


def raw_psd():
    d = np.load(HERE / "results" / "jan_psd.npz")
    fm, pm = d["raw_f"], d["raw_db"]
    S = 10 ** (np.interp(F, fm, pm) / 10)
    meas_full = S.copy()
    band = (F >= BAND[0]) & (F <= BAND[1])
    box = np.trapezoid(S[band], F[band]) / (BAND[1] - BAND[0])          # the measured call power, spread flat
    s120, s240 = (10 ** (np.interp(f, fm, pm) / 10) for f in (F_SHAPED, 2 * F_SHAPED))
    p = np.log2(s240 / s120)                                              # measured power slope per octave
    lo = (F < F_SHAPED) & BOX_CALL
    S[lo] = s120 * (np.maximum(F[lo], 1.0) / F_SHAPED) ** p + 10 ** (FLOOR_DB / 10) + box * band[lo]
    hi = F > fm[-1]
    S0, f0 = 10 ** (pm[-1] / 10), fm[-1]
    meas = np.trapezoid(S[~hi], F[~hi])

    def total(alpha):
        return meas + np.trapezoid(S0 * (F[hi] / f0) ** alpha, F[hi])

    lo, hi_a = -1.0, 3.0                                            # bisection on the exponent
    for _ in range(60):
        mid = 0.5 * (lo + hi_a)
        lo, hi_a = (mid, hi_a) if total(mid) < 0.25 else (lo, mid)
    alpha = 0.5 * (lo + hi_a)
    S[hi] = S0 * (F[hi] / f0) ** alpha
    return S, alpha, meas, dict(box_db=10 * np.log10(box), slope_db_oct=10 * np.log10(2) * p, meas_full=meas_full)


def noise_only(S):
    """The shaped noise alone: above 120 kHz as measured (and extended), below 120 kHz its measured power law."""
    d = np.load(HERE / "results" / "jan_psd.npz")
    fm, pm = d["raw_f"], d["raw_db"]
    s120, s240 = (10 ** (np.interp(f, fm, pm) / 10) for f in (F_SHAPED, 2 * F_SHAPED))
    p = np.log2(s240 / s120)
    Sn = S.copy()
    lo = F < F_SHAPED
    Sn[lo] = s120 * (np.maximum(F[lo], 1.0) / F_SHAPED) ** p
    floor = 10 * np.log10(np.median(10 ** (pm[(fm > 1e3) & (fm < 15e3)] / 10)))
    return Sn, 10 * np.log10(2) * p, floor


def filters():
    """name -> (|H(F)|^2, group delay at the output rate over F [output samples], operations per output sample)."""
    out = {}
    w = 2 * np.pi * F / FS
    for n in (1, 2, 3, 4, 5):                                       # CIC, R = 10, M = 1
        with np.errstate(invalid="ignore", divide="ignore"):
            h = np.where(F == 0, 1.0, np.sin(w * R / 2) / (R * np.sin(w / 2)))
        out[f"CIC{n}"] = dict(H2=h ** (2 * n), gd=np.full_like(F, n * (R - 1) / 2 / R),
                              ops=f"{n * R + n} additions, no multiplications")
    b = signal.firwin(512, FC / (FS / 2))                           # rtisdev's PDM filter
    _, h = signal.freqz(b, 1, worN=F, fs=FS)
    out["FIR512"] = dict(H2=np.abs(h) ** 2, gd=np.full_like(F, (len(b) - 1) / 2 / R),
                         ops="512 additions of coefficients (1-bit input), computed only every 10th sample")
    for n in (4, 6):                                                # Butterworth, as SOS (stable at fc/fs = 0.022)
        sos = signal.butter(n, FC, fs=FS, output="sos")
        _, h = signal.sosfreqz(sos, worN=F, fs=FS)
        wg = F[1:-1]
        gd = np.zeros_like(F)
        for s in sos:
            _, g = signal.group_delay((s[:3], s[3:]), w=F[1:-1], fs=FS)
            gd[1:-1] += g
        gd[0], gd[-1] = gd[1], gd[-2]
        out[f"Butter{n}"] = dict(H2=np.abs(h) ** 2, gd=gd / R,
                                 ops=f"{5 * n // 2 * R} multiplications ({n // 2} biquads x 5, at every one of the 10 input samples)")
    return out


N_COMP = 31                      # taps of the CIC compensator at 450 kHz


def compensator(n_cic=5, taps=N_COMP):
    """A FIR at 450 kHz after a CIC_n: inverse-sinc up to 80 kHz (flattens the droop), stop band from 120 kHz (removes
    the shaped noise between 120 and 225 kHz). Least-squares design. -> (coefficients, |H(f)|^2 on the output grid)."""
    fo = F[F <= FS_OUT / 2]
    fg = np.linspace(0, FS_OUT / 2, 2000)
    w = 2 * np.pi * fg / FS
    with np.errstate(invalid="ignore", divide="ignore"):
        cic = np.where(fg == 0, 1.0, np.abs(np.sin(w * R / 2) / (R * np.sin(w / 2)))) ** n_cic
    bands = [0, 80e3, 120e3, FS_OUT / 2]
    pb = fg <= 80e3
    desired = np.interp(np.array([0, 80e3]), fg, 1 / cic)
    b = signal.firls(taps, bands, [desired[0], desired[1], 0, 0], fs=FS_OUT)
    # refine: least squares on the exact inverse-sinc shape in the pass band
    freqs = np.r_[fg[pb], fg[fg >= 120e3]]
    target = np.r_[1 / cic[pb], np.zeros((fg >= 120e3).sum())]
    wts = np.r_[np.ones(pb.sum()), 0.3 * np.ones((fg >= 120e3).sum())]
    n = np.arange(taps) - (taps - 1) / 2
    A_ = np.cos(2 * np.pi * freqs[:, None] / FS_OUT * n[None, :])           # symmetric (linear-phase) FIR
    b = np.linalg.lstsq(A_ * wts[:, None], target * wts, rcond=None)[0]
    _, h = signal.freqz(b, 1, worN=fo, fs=FS_OUT)
    return b, np.abs(h) ** 2


def fold(S1, parts=False):
    """One-sided input PSD over F (0..FS/2) -> one-sided output PSD at FS_OUT over 0..FS_OUT/2 (decimation by R):
    every output frequency collects the R input frequencies f + k FS_OUT (k = 0..R-1, wrapped to +-FS/2).
    k = 0 is the part that was already there, k > 0 the part that the down-sampling folds in.
    parts=True -> (fo, total, folded part)."""
    fo = F[F <= FS_OUT / 2]
    Sout = np.zeros_like(fo); Sfold = np.zeros_like(fo)
    for k in range(R):
        fk = np.abs((fo + k * FS_OUT + FS / 2) % FS - FS / 2)
        v = np.interp(fk, F, S1)
        Sout += v
        if k:
            Sfold += v
    return (fo, Sout, Sfold) if parts else (fo, Sout)


def main():
    S, alpha, meas, info = raw_psd()
    res = dict(alpha=alpha, measured_power=meas, total_power=float(np.trapezoid(S, F)),
               box_db=info["box_db"], slope_db_oct=info["slope_db_oct"], floor_db=FLOOR_DB)
    fo, So, Sf = fold(S, parts=True)
    res["check_power_after_fold_without_filter"] = float(np.trapezoid(So, fo))      # must equal total_power
    res["nofilter_floor_db"] = float(10 * np.log10(np.median(So)))
    np_nofilter = dict(nofilter_out=So, nofilter_fold=Sf)
    flt = filters()
    np_out = dict(F=F, S=S, S_meas=info["meas_full"])
    Sn, slope_n, floor_db = noise_only(S)
    np_out["S_noise"] = Sn
    res["noise_slope_db_oct"] = slope_n
    res["selfnoise_bound_db"] = floor_db
    band = (F >= BAND[0]) & (F <= BAND[1])
    raw_inband = np.trapezoid(S[band], F[band])
    res["raw_inband_power"] = raw_inband
    for name, d in flt.items():
        fo, So, Sf = fold(d["H2"] * S, parts=True)
        b = (fo >= BAND[0]) & (fo <= BAND[1])
        # the in-band noise after decimation: what the band itself brings (through the filter) and what folds in
        direct = np.trapezoid((d["H2"] * S)[band], F[band])
        total = np.trapezoid(So[b], fo[b])
        gd_band = d["gd"][band]
        res[name] = dict(
            droop_db_80k=float(10 * np.log10(d["H2"][np.argmin(abs(F - 80e3))])),
            droop_db_20k=float(10 * np.log10(d["H2"][np.argmin(abs(F - 20e3))])),
            att_db_370k=float(10 * np.log10(d["H2"][np.argmin(abs(F - 370e3))])),
            inband_noise_db=float(10 * np.log10(total)), inband_direct_db=float(10 * np.log10(direct)),
            folded_over_direct_db=float(10 * np.log10(max(total - direct, 1e-30) / direct)),
            out_noise_100_225_db=float(10 * np.log10(np.trapezoid(So[fo >= 100e3], fo[fo >= 100e3]))),
            gd_mean=float(gd_band.mean()), gd_spread=float(np.ptp(gd_band)), ops=d["ops"])
        np_out[name + "_H2"] = d["H2"]; np_out[name + "_gd"] = d["gd"]; np_out[name + "_out"] = So
        np_out[name + "_fold"] = Sf
        fo_n, Son, Sfn = fold(d["H2"] * Sn, parts=True)
        bn = (fo_n >= BAND[0]) & (fo_n <= BAND[1])
        dn, fn = np.trapezoid((Son - Sfn)[bn], fo_n[bn]), np.trapezoid(Sfn[bn], fo_n[bn])
        res[name].update(noise_direct_db=float(10 * np.log10(dn)), noise_folded_db=float(10 * np.log10(fn)),
                         noise_fold_vs_own_db=float(10 * np.log10(fn / dn)),
                         noise_rise_db=float(10 * np.log10((dn + fn) / dn)),
                         noise_psd_50k=float(10 * np.log10(Son[np.argmin(abs(fo_n - 50e3))])),
                         noise_psd_30k=float(10 * np.log10(Son[np.argmin(abs(fo_n - 30e3))])))
        np_out[name + "_noise_out"] = Son; np_out[name + "_noise_fold"] = Sfn
    # the standard hardware chain: CIC5 at 4.5 MHz, then a short compensating FIR at 450 kHz (Jan's review, 15:45)
    bc, Hc2 = compensator(5)
    cic5 = flt["CIC5"]["H2"]
    fo_c, So_c, Sf_c = fold(cic5 * S, parts=True)
    _, Son_c, Sfn_c = fold(cic5 * Sn, parts=True)
    Hc2o = Hc2
    So_c, Sf_c, Son_c, Sfn_c = So_c * Hc2o, Sf_c * Hc2o, Son_c * Hc2o, Sfn_c * Hc2o
    bn = (fo_c >= BAND[0]) & (fo_c <= BAND[1])
    dn, fn = np.trapezoid((Son_c - Sfn_c)[bn], fo_c[bn]), np.trapezoid(Sfn_c[bn], fo_c[bn])
    i80 = np.argmin(abs(F - 80e3)); j80 = np.argmin(abs(fo_c - 80e3))
    res["CIC5+FIR31"] = dict(
        droop_db_80k=float(10 * np.log10(cic5[i80] * Hc2o[j80])), droop_db_20k=0.0,
        att_db_370k=float(10 * np.log10(cic5[np.argmin(abs(F - 370e3))])),
        inband_noise_db=float("nan"), inband_direct_db=float("nan"), folded_over_direct_db=float("nan"),
        out_noise_100_225_db=float(10 * np.log10(np.trapezoid(So_c[fo_c >= 100e3], fo_c[fo_c >= 100e3]))),
        gd_mean=float(5 * (R - 1) / 2 / R + (N_COMP - 1) / 2), gd_spread=0.0,
        ops=f"55 additions + {(N_COMP + 1) // 2} multiplications (symmetric {N_COMP}-tap FIR at 450 kHz)",
        noise_direct_db=float(10 * np.log10(dn)), noise_folded_db=float(10 * np.log10(fn)),
        noise_fold_vs_own_db=float(10 * np.log10(fn / dn)), noise_rise_db=float(10 * np.log10((dn + fn) / dn)),
        noise_psd_50k=float(10 * np.log10(Son_c[np.argmin(abs(fo_c - 50e3))])),
        noise_psd_30k=float(10 * np.log10(Son_c[np.argmin(abs(fo_c - 30e3))])),
        droop_ripple_db=float(np.ptp(10 * np.log10(np.interp(fo_c[bn], F, cic5) * Hc2o[bn]))))
    np_out["CIC5+FIR31_noise_out"] = Son_c; np_out["comp_b"] = bc
    # rise of the in-band noise above the measured floor (upper bound of the microphone's own noise)
    floor_lin = 10 ** (floor_db / 10) * (BAND[1] - BAND[0])
    for name, v in res.items():
        if isinstance(v, dict) and "noise_direct_db" in v:
            dn_, fn_ = 10 ** (v["noise_direct_db"] / 10), 10 ** (v["noise_folded_db"] / 10)
            v["rise_above_floor_db"] = float(10 * np.log10((dn_ + fn_ + floor_lin) / (dn_ + floor_lin)))
    for name, d in flt.items():                                       # delay range over the call band, in us
        g = d["gd"][band] / FS_OUT * 1e6
        res[name].update(gd_min_us=float(g.min()), gd_max_us=float(g.max()))
    res["CIC5+FIR31"].update(gd_min_us=res["CIC5+FIR31"]["gd_mean"] / FS_OUT * 1e6,
                             gd_max_us=res["CIC5+FIR31"]["gd_mean"] / FS_OUT * 1e6)
    np_out["F_out"] = fo
    np_out.update(np_nofilter)
    np.savez(HERE / "results" / "analysis.npz", **np_out)
    (HERE / "results" / "analysis.json").write_text(json.dumps(res, indent=2))
    print(f"alpha {alpha:.2f}, measured part holds {meas:.4f} of 0.25 V^2")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:8s} droop80 {v['droop_db_80k']:6.2f}  att370 {v['att_db_370k']:6.1f}  inband {v['inband_noise_db']:6.1f}"
                  f"  folded/direct {v['folded_over_direct_db']:6.1f}  100-225k {v['out_noise_100_225_db']:6.1f}"
                  f"  gd {v['gd_mean']:.2f} +- {v['gd_spread']:.2f}")


if __name__ == "__main__":
    main()
