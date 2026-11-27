# 10.4 From One Bit at 4.5 MHz to 450 kHz

Code and data of chapter 10.4 of *The Questions of an Echolocator*. Run the scripts from this folder's `code/` (or all chapters with `python run_all.py` in the root). They write `figures/` (and caches in `results/`). About 2 min on one core.

## Scripts

- `code/digitize_jan.py`: Digitize the two Welch PSD curves of Jan's figure (data/jan_pdm_psd_figure.png, panels e and f): f) the raw 1-bit PDM stream of an eRTIS microphone at 4.5 MHz, e) the same after the 100 kHz low-pass. Axes calibrated on the plot frames (pixel rows/columns of the frame lines). Writes results/jan_psd.npz.
- `code/raw_pdm.py`: The real eRTIS PDM streams (data/pdm_noise_2026-10-31: 32 x SPH0641LU4H-1, 4.5 MHz, 2 s, emitter off).
- `code/make_figures.py`: Figures for note 3 (PDM microphones and decimation). Runs digitize_jan.py and analysis.py first. Writes figures/.
- `code/analysis.py`: Decimating the eRTIS PDM streams from 4.5 MHz (1 bit) to 450 kHz: CIC, FIR and IIR (Butterworth) compared.
- `code/modulator.py` (module): A 1-bit sigma-delta modulator, as inside a PDM MEMS microphone, in error-feedback form.

## Data

- `data/jan_pdm_psd_figure.png`
- `data/pdm_noise_2026-10-31/mic_coordinates.mat`
- `data/pdm_noise_2026-10-31/pdm_emitter_off_2s_uint32.npy`
- `data/pdm_noise_2026-10-31/README.md`
