"""The bat numbers of book note 11.1, each with its source. Nothing in this file is invented.

Every value is a number reported in the cited source (key in brackets, see the bibliography of the note). Ranges are
kept as (low, high). None means that we did not find the value in a source we could read, and the note prints a TODO
for it. A biologist should check every entry before the note is published (TODO in the README).

Sources:
  surlykke2009   Surlykke, Pedersen and Jakobsen 2009, Proc. R. Soc. B 276:853 (full text read, PMC2664374).
  hulgard2016    Hulgard, Moss, Jakobsen and Surlykke 2016, J. Exp. Biol. 219:334 (abstract only).
  moss2010       Moss and Surlykke 2010, Front. Behav. Neurosci. 4:33 (full text read, PMC2927269), a review that
                 gives the E. fuscus numbers of Surlykke and Moss 2000 and others.
  vanderelst2011 Vanderelst, Reijniers, Steckel and Peremans 2011, PLoS ONE 6:e20627 (full text read).
  vanderelst2013 Vanderelst, Lee, Geipel, Kalko, Kuo and Peremans 2013, Front. Physiol. 4:191 (full text read).
  linnenschmidt2016 Linnenschmidt and Wiegrebe 2016, Sci. Rep. 6:29222 (as summarized in the ERTF project survey).
  neuweiler1987  Neuweiler et al. 1987, Behav. Ecol. Sociobiol. 20:53 (abstract): R. rouxii in Sri Lanka.
  kalko1989      Kalko and Schnitzler 1989, Behav. Ecol. Sociobiol. 24:225 (abstract): M. daubentonii buzz.
  vandesijpe2011 Van De Sijpe 2011, Lutra 54:17, Table 2: M. daubentonii pulse intervals in natural flight.
  burgin2019     Burgin 2019 and Wilson and Mittermeier 2019, Handbook of the Mammals of the World, vol. 9
                 (ear lengths, R. formosae call duration).
  fenton2011     Fenton et al. 2011, Acta Chiropterol. 13:169 (abstract): harmonics of E. fuscus.
  (looked up 2026-11-24 for Jan's review of 5.1)
  ertf2026       Steckel, data descriptor in preparation, project `2026 - Bat ERTF Meshes` (head meshes: span, ear and
                 emitter landmarks, calibrated mouth piston radii). Copied: `data/ertf_species.toml`,
                 `data/ertf_table_meshes.tex`, project commit 46a7c49.
"""

# Head meshes of the ERTF dataset (ertf2026): largest extent of the mesh, in mm (table_meshes.tex).
SPAN_MM = {"efusc": 30, "mdaub": 22, "rrouxi": 25, "rform": 40, "pdisc": 39}

SPECIES = {
    "efusc": dict(
        name="Eptesicus fuscus", short="E. fuscus", kind="FM", emitter="mouth",
        # Search phase, field: shallow sweep 26 to 24 kHz, up to 15-20 ms, 5-10 calls/s [moss2010].
        search=dict(f=(24e3, 26e3), T=(15e-3, 20e-3), rate=(5, 10), src="moss2010"),
        # Approach phase: fundamental 65 to 25 kHz, 2-5 ms, 20-80 calls/s [moss2010].
        approach=dict(f=(25e3, 65e3), T=(2e-3, 5e-3), rate=(20, 80), src="moss2010"),
        # Terminal buzz: 0.5-1 ms, up to about 170 calls/s [moss2010].
        buzz=dict(T=(0.5e-3, 1e-3), rate=(None, 170), src="moss2010"),
        # Source level: average maximum 138 dB rms re 20 uPa at 0.1 m, search calls in the wild [hulgard2016].
        sl_01=138, sl_src="hulgard2016",
        # Mouth piston calibrated to a 30 deg half-amplitude angle at 35 kHz (field, hulgard2016) [ertf2026].
        piston_a=6.59e-3, piston_src="ertf2026",
        # Field beam: half-amplitude angle 30 deg at 35 kHz, directivity index 13 dB [hulgard2016, Results].
        half_field=(35e3, 30), di_field=13,
        # Second harmonic: relative to the fundamental, about 30 dB weaker in open-air foraging than in a flight room [fenton2011, abstract].
        h2_db_field=-30,
        ear_mm=(10, 20), ear_src="burgin2019",
        mass_g=None,
    ),
    "mdaub": dict(
        name="Myotis daubentonii", short="M. daubentonii", kind="FM", emitter="mouth",
        # Field search calls: first harmonic 90 to 35 kHz, 4-5 ms [surlykke2009]. Repetition rate not given there.
        # Search rate: median pulse intervals of 46.7 to 81.5 ms in natural flight, about 12 to 21 calls/s
        # [vandesijpe2011, Table 2].
        search=dict(f=(35e3, 90e3), T=(4e-3, 5e-3), rate=(12, 21), src="surlykke2009"),
        # Terminal buzz II: 155 to 210 calls/s, calls of 0.25 to 0.3 ms [kalko1989].
        buzz=dict(T=(0.25e-3, 0.3e-3), rate=(155, 210), src="kalko1989"),
        # A prominent second harmonic [surlykke2009, Fig. 2], its level relative to the fundamental not found.
        ear_mm=(9, 14), ear_src="burgin2019",
        # Source level: 119 +- 4 dB rms re 20 uPa at 0.1 m in the field, 111 +- 4 in the laboratory [surlykke2009].
        sl_01=119, sl_lab_01=111, sl_src="surlykke2009",
        # Equivalent piston radius at 55 kHz: 6.4 mm field (DI 16.2 dB), 3.4 mm laboratory (DI 10.7 dB) [surlykke2009].
        piston_a=6.4e-3, piston_a_lab=3.4e-3, piston_src="surlykke2009",
        # Field half-amplitude angles (deg) against frequency (kHz), Surlykke et al. 2009, Table 1, as copied in the
        # ERTF project (docs/mouth_emitter_calibration.md). 45, 55 and 75 kHz checked against the full text.
        half_angle=((45, 25), (50, 22), (55, 20), (60, 18), (65, 17), (70, 16), (75, 14)),
        half_angle_lab=((55, 40),),
        mass_g=None,
    ),
    "rrouxi": dict(
        name="Rhinolophus rouxii", short="R. rouxii", kind="CF-FM", emitter="nostrils",
        # CF: second harmonic about 80 kHz, weaker fundamental about 40 kHz; about 105 dB at 10 cm [vanderelst2011]
        # (unit and rms or peak not legible in the text we read).
        cf=80e3, cf1=40e3, sl_01=105, sl_src="vanderelst2011",
        # Sri Lanka: CF (second harmonic) 73.5 to 79 kHz, CF part about 40 to 50 ms, fundamental usually up to
        # 30 dB fainter, about 10 calls/s from a perch [neuweiler1987]. Duration of the FM tail not found.
        cf_range=(73.5e3, 79e3), T_cf=(40e-3, 50e-3), rate_perch=9.6,
        ear_mm=(14.5, 22), ear_src="burgin2019",
        mass_g=None,
    ),
    "rform": dict(
        name="Rhinolophus formosae", short="R. formosae", kind="CF-FM", emitter="nostrils",
        # CF about 43 kHz, FM parts from 36 to 43 kHz; adults about 21 g, forearm 58 mm [vanderelst2013].
        cf=43e3, fm=(36e3, 43e3), sl_01=None, sl_src=None,
        # The CF at 43 kHz is the second harmonic (first overtone), other harmonics 30 to 40 dB weaker
        # [vanderelst2013]. Whole call 36 to 63 ms [burgin2019]. Durations of CF and FM parts separately not found.
        T_call=(36e-3, 63e-3),
        ear_mm=(24.5, 33), ear_src="burgin2019",
        mass_g=21,
    ),
}

# The -3 dB emission beam of Phyllostomus discolor: about 33 deg wide and 37 deg high at a spectral centroid of
# about 67 kHz [linnenschmidt2016].
PDISC_BEAM = dict(width=33, height=37, f=67e3)
