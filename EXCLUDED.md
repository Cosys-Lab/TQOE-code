# Not in this release

Scripts of the book that are left out, with the reason. Most need a source outside the book (the PDF of a
paper, a lab data folder, a raw dataset) or read material whose licence does not allow redistribution
yet. The figures they make are in the book.

| Chapter | Script | Reason |
|---|---|---|
| 03.1 - Mirrors and Scatterers | paper_figures.py | reads material that does not ship: data/hall_frame.npz (digitized from laurijssen2026 (eRTIS in the wild, IEEE Open Journal): licence to check) |
| 03.2 - How Small Can We See | paper_figures.py | reads material that does not ship: data/flrtis_moth_overlay.jpg (from the FL-RTIS paper (IEEE Sensors Letters 2025): licence to check) |
| 04.1 - The Matched Filter | paper_figures.py | reads material that does not ship: data/pole_echo_measured.npz (digitized from a paper raster: licence to check) |
| 05.1 - A Bat's Sonar in Numbers | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 06.2 - The Point-Spread Function of an Array | rework_reijniers.py | reads material that does not ship: figures/reijniers_psf.pdf (a paper figure or a large cache) |
| 06.3 - Delay-and-Sum | paper_figures.py | reads material that does not ship: data/two_poles_measured.npz (digitized from laurijssen2026: licence to check); photo measured_two_poles_angle.pdf (rights); photo measured_two_poles_range.pdf (rights) |
| 07.6 - From Image to Detections, With Error Bars | tro2013.py | reads material that does not ship: data/tro2013_fig7.npz (from Steckel et al., IEEE T-RO 2013 (not open access)) |
| 08.1 - Two Ears, One Emitter | prepare_data.py | needs a source outside the book (FileNotFoundError) |
| 08.2 - The Head-Related Transfer Function | extract_ertf.py | needs a source outside the book (FileNotFoundError) |
| 08.2 - The Head-Related Transfer Function | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 08.3 - From Spectrum to Direction | extract_ertf.py | needs a source outside the book (IndexError) |
| 08.3 - From Spectrum to Direction | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 08.4 - Beam Steering in Nose-Emitting Bats | extract_ertf.py | needs a source outside the book (RuntimeError) |
| 08.4 - Beam Steering in Nose-Emitting Bats | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 09.1 - Building a Bat Head | prepare_data.py | needs a source outside the book (FileNotFoundError) |
| 09.1 - Building a Bat Head | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 09.2 - Ears or Arrays | extract_ertf.py | needs a source outside the book (IndexError) |
| 10.1 - Emitters, Apertures and Baffles | extract_measurements.py | needs a source outside the book (OSError) |
| 10.1 - Emitters, Apertures and Baffles | paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 10.3 - Microphones | paper_figures.py | reads material that does not ship: data/waveguide_bare_cal.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check); data/waveguide_bare_meas.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check); data/waveguide_bare_sim.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check); data/waveguide_wg_cal.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check); data/waveguide_wg_meas.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check); data/waveguide_wg_sim.png (from Laurijssen et al., IEEE Sensors Journal 2024: licence to check) |
| 12.3 - Sizing an Array | paper_figures.py | reads material that does not ship: data/tro2013_montecarlo.npz (from Steckel et al., IEEE T-RO 2013 (not open access)) |
| 12.5 - Spatial Sampling, Part 2 | paper_figures.py | reads material that does not ship: photo batslam2015_energyscapes.png (rights); photo batslam2015_experience_map.png (rights); photo batslam2015_flow_path.png (rights) |
| 13.3 - Subsumption | import_robot_data.py | needs a source outside the book (FileNotFoundError) |
| 13.3 - Subsumption | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.1 - Where Is the Robot | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.2 - Odometry and Its Drift | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.3 - Pose Graphs | replot_rtisslam3d.py | reads material that does not ship: data/rtisslam3d_trajectory_paper.pdf (a paper figure of the RTISSLAM-3D paper) |
| 14.3 - Pose Graphs | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.4 - Have I Been Here Before | real_hall_figure.py | reads material that does not ship: data/batslam2_real_world.pdf (a paper figure of the BatSLAM2 paper) |
| 14.4 - Have I Been Here Before | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.5 - Two Sonar Maps | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 14.6 - One Model Does Not Fit All Reflectors | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 15.1 - Simulating Echoes | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 15.2 - Ray Tracing Real Geometry | render_pdisc.py | needs a source outside the book (IndexError) |
| 15.2 - Ray Tracing Real Geometry | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 16.1 - Your Own Motion Is the Teacher | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 16.2 - Why We Learn an HRTF With a Small MLP | run_fits.py | fails: ModuleNotFoundError |
| 16.2 - Why We Learn an HRTF With a Small MLP | sh_bandwidth.py | needs a source outside the book (IndexError) |
| 17.3 - From Sonar to LiDAR | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 18.1 - Recognizing Things by Their Echoes | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 18.2 - Learning to Drive From Echoes | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 19.1 - Bats Use Acoustic Mirrors | extract_geipel_data.py | needs a source outside the book (StopIteration) |
| 19.1 - Bats Use Acoustic Mirrors | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 19.2 - Flowers That Want to Be Found | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 19.2 - Flowers That Want to Be Found | sonotracelab_figure.py | needs a source outside the book (StopIteration) |
| 20.1 - Finding Air Leaks | rework_paper_figures.py | needs a source outside the book (StopIteration) |
| 20.2 - Dust, Fog and Mud | rework_paper_figures.py | needs a source outside the book (FileNotFoundError) |
| 21.1 - Conclusions and Open Questions | erc_illustrations.py | needs a source outside the book (FileNotFoundError) |
