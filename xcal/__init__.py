"""xcal: label-free temporal calibration of RGB-event detectors.

Package of pure-numpy library modules; the scripts in xscripts/ run them (base python):
  xcal.tracks   label-free sync-detection tracks, leave-current-out speeds, pass matching, label association
  xcal.timing   per-recording sufficient statistics and per-cell estimates: lambda_hat, lambda_lab_det and the sync
                lag of the detection boxes (criteria version 2), the version-1 readout reference, internal delay
                mu_hat, cross-fitted correction, timing card
  xcal.gates    gates G1-G3 and the verdict
  xcal.freeze   registration freeze and verification
  xcal.audit    label-timing audit core
  xcal.monitor  AP by frame age from stored probe shards
  xcal.aprec    mAP recovered by the label-free correction on stale-frame streams
Run the analyses with `python xscripts/xcal_run.py --cells x_cafr_fix0_s0` from the code root. Python 3.8
compatible; numpy, PyYAML and the standard library only (no torch).
"""
