# eRTIS v3D — raw PDM recording, emitter off (noise-shaping analysis)

Recorded 2026-10-31 on the Jetson Orin Nano (cosyslab@192.168.0.240) with
`ertis_host.py stream --mode mic --blocks 1100` (no `--fire`, no schedule): the **full 2 s** stream. **The speaker was never driven.**
tx_mark = 0xFFFFFFFF in every block, so no chirp was played. The room was unchanged during the recording (lab ambient).

## Goal for the analysis
Characterise the **sigma-delta noise shaping** of the 32 PDM microphones: the spectrum of the raw 1-bit streams from DC to
fs/2 = 2.25 MHz. Useful outputs: the in-band noise floor (the sonar uses 20–85 kHz), the frequency where the shaped noise starts to rise,
the slope of the rise (dB/decade, which gives the modulator order), the out-of-band plateau or peak, any spurious lines, and the
spread across channels (left vs right of each stereo pair = low vs high half-word, see below).

## Sensor / acquisition facts
| | |
|---|---|
| Microphones | 32 × Knowles SPH0641LU4H-1 (digital PDM MEMS), in stereo pairs sharing 16 data lines |
| PDM clock | 4.5 MHz (TIM8 on an STM32F429, 180 MHz / 40), duty 52.5 % |
| Sample rate of this file | **fs = 4 500 000 Hz** per channel, 1 bit per sample |
| Duration | **9 002 400 samples = 2.0005 s**, contiguous (0 dropped blocks, no gaps) |
| Capture delay | 35 × 5.56 ns (the clean setting; 0 gives sporadic bit errors on ch0–15) |
| Firmware | 0x0200 |
| Emitter | off: no DAC chirp, so the DAC sat at midscale. The speaker amplifier state was not checked. |

Note: the SPH0641LU4H-1 picks its power/performance mode from the PDM clock frequency. Check the datasheet for the mode at
4.5 MHz; the noise shaping measured here is for that operating point.

## Files
| File | Content |
|---|---|
| `pdm_emitter_off_2s_uint32.npy` | numpy array, shape (9002400,), dtype uint32. Element n = time sample n. **Bit i = microphone channel i** (bit value 1 → +1, 0 → −1). |
| `mic_coordinates.mat` | `mic_pos_final_pos`, 32 × 2, mic positions in mm (x, y) in the array plane. Row i = channel i = bit i. |

### Bit / channel mapping
- Bits 0–15 = low half-word = data lines PI0..PI15 sampled at one clock edge (the first mic of each stereo pair).
- Bits 16–31 = high half-word = the same lines sampled at the other edge (the second mic of each pair).
- So channels i and i+16 share a data line.

## Loading / suggested approach
```python
import numpy as np
w = np.load("pdm_emitter_off_2s_uint32.npy")               # (9002400,) uint32
x = ((w >> np.uint32(ch)) & 1).astype(np.float32) * 2 - 1    # one channel as ±1, fs = 4.5e6
```
- Unpack **one channel at a time** on small machines: all 32 channels as float32 take 1.15 GB, and Welch copies on top of
  that got OOM-killed on the 8 GB Jetson.
- Welch with nperseg = 2^16 (69 Hz bins, ~273 Hann segments at 50 % overlap) gives a PSD in FS²/Hz (full scale = ±1),
  with about ±0.3 dB variance per bin. Use 2^18 (17 Hz) to resolve narrow lines, or 2^12 for smooth broadband curves.
- With 2 s you can also average the PSD over the 32 channels and check that it is stationary (compare the first and the second second).
- Use a log frequency axis to read the slope; check 20–85 kHz separately.
- Sanity check already done: the ones fraction is 0.500 on every channel (no stuck bits).
- The 2 s length allows bins down to ~1 Hz, and the in-band floor can be estimated to a fraction of a dB.

## Context
Project: eRTIS v3D 3D in-air sonar (Cosys-Lab, University of Antwerp). Repo and log: `~/eRTIS/README.md`, `~/eRTIS/HANDOFF.md`.
Known from earlier measurements:
- Coherent electronic noise across the array: about 4 spatial patterns per frequency bin hold 74 % of the in-band noise power.
- The sonar processing low-passes at about 100 kHz and uses only 20–85 kHz.
