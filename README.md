<div align="center">

# Temporal-trust

### Multisensor object detectors learn how far to trust stale inputs

Peijun Shi, Chee-Onn Chow, Wei Ru Wong

Universiti Malaya

</div>

<p align="center"><a href="README_zh.md">中文说明</a></p>

## Overview

Multisensor detectors fuse inputs captured at different moments, and latency is usually compensated as if a
detector followed each input completely. The code in this repository measures, without labels, how far a trained
detector actually follows a stale input, a learned weight we call temporal trust. It compares the boxes a detector
gives for synchronous inputs with those for stale versions of one input, reads the temporal trust and the
detector's internal delay from how far the boxes move, and corrects the boxes by the measured amount. The analyses
cover RGB-event detectors on the DSEC-Det and PKU-DAVIS-SOD datasets and the camera-LiDAR detector BEVFusion on the
nuScenes dataset.

## Reproduce the results

The released probe outputs let every number of the paper be recomputed on a CPU. The scripts work below
`/root/autodl-tmp/paper11` and need Python 3.8 or later with NumPy and PyYAML.

```bash
mkdir -p /root/autodl-tmp/paper11
git clone https://github.com/Peijun1122/Temporal-trust.git /root/autodl-tmp/paper11/code
cd /root/autodl-tmp/paper11/code
export BASE_PYTHON=$(command -v python3) BASE_PY=$(command -v python3)
tar -xf P11_repro.tar -C /           # the archive below
bash reproduce/0_selftest.sh         # self-tests; the last line reads RUN_SELFTESTS ALL PASSED
bash reproduce/1_freeze.sh           # freezes the criteria and the code, then time-stamps them over the network
WORKERS=24 bash reproduce/4_analyze.sh
```

Without network access the time stamp fails; the freeze still holds, and `ALLOW_UNSTAMPED=1` in front of the last
command runs the analyses. They write `/root/autodl-tmp/paper11/explore/results/<analysis>_<time>/`:

| Result | Output |
|---|---|
| Temporal trust and internal delay of each detector | `xcal` |
| Box correction, baselines and label oracles | `xbase`, `xap` |
| Confirmatory round | `xconfirm` |
| Trust law and its test on DSEC-Det | `xlaw` |
| BEVFusion under stale camera and LiDAR inputs | `xc1_v2`, `xc1`, `xc1_sens_v2` |

The timing audit (`xaudit`) needs the datasets, and the BEVFusion metrics need the environment of
`hosts/bevfusion/setup_env.sh` and the nuScenes validation set.

## Data and weights

The [Google Drive folder](https://drive.google.com/drive/folders/1HMudxsVAhoOAkUIYdZUTLD6e_sUj9yAy) holds
`P11_repro.tar`: the probe outputs of every detector, the trained weights, and the registrations and results of the
original runs.

## Detectors

`hosts/` holds the probes of DAGr, ERA-Det and BEVFusion. `reproduce/2_probe_dagr.sh` and `reproduce/3_bevfusion.sh`
rerun the DAGr and BEVFusion probes after `hosts/dagr/setup_env.sh` and `hosts/bevfusion/setup_env.sh`. The CAFR and
FAOD fine-tunes and probes ran inside the authors' training harness, which is not part of this repository; their
weights and outputs are in the data archive.

## License

Apache License 2.0, see `LICENSE`. The base detectors, their weights and the datasets keep their own licenses.

## Citation

See `CITATION.cff`.
