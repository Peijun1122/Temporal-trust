<div align="center">


## Multisensor object detectors learn how far to trust stale inputs

Peijun Shi, Chee-Onn Chow, Wei Ru Wong

Universiti Malaya

</div>

<p align="center"><a href="README.md">English</a></p>

## 概述

多传感器检测器融合的输入来自不同时刻，而现有的时延补偿通常默认检测器完全跟随每一路输入。本仓库的代码不用标注就能测出训练好的检测器实际跟随旧输入的程度，我们把这个学到的权重称为时间信任（temporal trust）。代码比较检测器在同步输入下和某一路输入变旧时给出的检测框，从框移动的距离读出时间信任和检测器的内部时延，再按测得的量校正检测框。分析涵盖 DSEC-Det 和 PKU-DAVIS-SOD 数据集上的 RGB-事件检测器，以及 nuScenes 数据集上的相机-激光雷达检测器 BEVFusion、UniTR 和 UniTR+LSS。

## 复现结果

用公开的探针输出，只用 CPU 就能重算论文里的每个数字。脚本只在 `/root/autodl-tmp/paper11` 下工作，需要 Python 3.8 或更高版本，以及 NumPy 和 PyYAML。

```bash
mkdir -p /root/autodl-tmp/paper11
git clone https://github.com/Peijun1122/Temporal-trust.git /root/autodl-tmp/paper11/code
cd /root/autodl-tmp/paper11/code
export BASE_PYTHON=$(command -v python3) BASE_PY=$(command -v python3)
tar -xf P11_repro.tar -C /           # 下面的两个数据包
tar -xf P11_repro_unitr.tar -C /
bash reproduce/0_selftest.sh         # 自检；最后一行应为 RUN_SELFTESTS ALL PASSED
bash reproduce/1_freeze.sh           # 冻结判据和代码，再通过网络打时间戳
WORKERS=24 bash reproduce/5_analyze.sh
```

新的登记会取代从数据包恢复出来的原始登记，原始登记仍留在 `explore/registration` 里，可以对照。没有网络时打时间戳会失败，但冻结已经完成，在最后一条命令前加 `ALLOW_UNSTAMPED=1` 即可运行分析。结果写到 `/root/autodl-tmp/paper11/explore/results/<分析名>_<时间>/`：

| 结果 | 输出 |
|---|---|
| 各检测器的时间信任和内部时延 | `xcal` |
| 检测框校正、基线和标注上限 | `xbase`、`xap` |
| 确认性检验 | `xconfirm` |
| 信任规律及其在 DSEC-Det 上的检验 | `xlaw` |
| BEVFusion 在旧相机和旧激光雷达输入下的表现 | `xc1_v2`、`xc1`、`xc1_sens_v2` |
| UniTR 在相同旧输入下的表现 | `xc2` |
| UniTR+LSS 与 UniTR 的对比 | `xc3` |

时间审计（`xaudit`）需要数据集；BEVFusion 和 UniTR 的分析要计算 nuScenes 指标，需要 `hosts/bevfusion/setup_env.sh` 和 `hosts/unitr/setup_env.sh` 建的环境以及 nuScenes 验证集。

## 数据和权重

[Google 云盘文件夹](https://drive.google.com/drive/folders/1HMudxsVAhoOAkUIYdZUTLD6e_sUj9yAy) 里有两个数据包：`P11_repro.tar` 包含 RGB-事件检测器和 BEVFusion 的探针输出、训练好的权重，以及原始运行的登记和结果；`P11_repro_unitr.tar` 补上 UniTR 和 UniTR+LSS 的探针输出、精度核对、登记和结果。

## 检测器

`hosts/` 里是 DAGr、ERA-Det、BEVFusion 和 UniTR 的探针。建好 `hosts/dagr/setup_env.sh`、`hosts/bevfusion/setup_env.sh` 和 `hosts/unitr/setup_env.sh` 的环境后，`reproduce/2_probe_dagr.sh`、`reproduce/3_bevfusion.sh` 和 `reproduce/4_unitr.sh` 可以重跑 DAGr、BEVFusion 和 UniTR 的探测；UniTR 和 UniTR+LSS 用 UniTR 公开的权重。CAFR 和 FAOD 的微调和探测在作者的训练框架里运行，这个框架不在本仓库里；它们的权重和探针输出都在 `P11_repro.tar` 中。

## 许可证

Apache License 2.0，见 `LICENSE`。各基础检测器、它们的权重和数据集沿用各自的许可证。

## 引用

见 `CITATION.cff`。
