"""xcal: label-free temporal calibration of RGB-event detectors (Paper 11 exploratory pilot, xcal contract 2026-11-27).

Package of pure-numpy library modules; the scripts in xscripts/ run them on the server (base python):
  xcal.tracks   label-free sync-detection tracks, leave-current-out speeds, pass matching, label association
                (contract 3.1, 3.2, 3.6; WP-A)
  xcal.timing   per-recording sufficient statistics and per-cell estimates: lambda_hat, lambda_lab_det and the sync
                lag of the detection boxes (criteria version 2), the version-1 readout reference, internal delay
                mu_hat, cross-fitted correction, timing card (contract 3.3-3.9, 4; WP-A)
  xcal.gates    gates G1-G3 and the verdict (contract 7; WP-G)
  xcal.freeze   registration freeze and verification (contract 8; WP-G)
  xcal.audit    label-timing audit core (contract 10; WP-B)
  xcal.monitor  confidence monitors and two-clock re-scoring (contract 11; WP-C)
  xcal.aprec    mAP recovered by the label-free correction on stale-frame streams (contract 15; follow-up)
Run the analyses with e.g. `python xscripts/xcal_run.py --cells x_cafr_fix0_s0` from the code root. Python 3.8
compatible; numpy, PyYAML and the standard library only (no torch).
"""
