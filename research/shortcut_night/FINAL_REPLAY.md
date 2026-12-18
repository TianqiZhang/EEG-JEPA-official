# NSP 冻结判别复跑与表头

使用 [FOLLOWUP_REPLAY](FOLLOWUP_REPLAY.md) 的本机受控 night 工作目录和环境，另需 SciPy（实测 1.17.1）。不访问其他库。沿用原眼、睡眠 P01 数据和清单、standard_1020.elc、既有初始化及 Ahost/G 末步学生、review/phys-*。如无旧聚合缓存，可用同环境的 physical.py 复原。确保 review/final 是新目录或同版本中断恢复。

```bash
set -eu
umask 077
export PYTHONPATH="$REPO:$CODE" ELC="$PWD/standard_1020.elc"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m unittest test_final test_guard test_night test_analysis
"$PY" -m final_cache eyes sleep
"$PY" -m final_score eyes sleep
"$PY" -m final_audit review/final/tables eyes sleep
```

仅审核后的 review/final/tables 聚合表进入 final/。缓存脚本用旧 layout 重新生成四套掩码、每窗每套 8 个固定隐藏位置，核对人、划分、位置、物理目标、局部块和每模型旧 Z。原始值只在构造标签和索引可见集合时使用，隐藏 patch 在时域及 FFT 编码前均已被 mask token 替换。所有前向都为 eval。审计脚本检查已发布的旧技能、区间和种子值、每项差的方向、五折权重选择。可在仓库内直接用 python final_audit.py final eyes sleep 检查聚合表。

## 估计

对每个目标维度按拟合侧均值和标准差标准化。每人先汇总目标、窗和掩码的平均平方误差。技能 = 1 − 人均 MSE / 使用拟合均值预测的人均 MSE。五带先在标准化后等权平均平方误差。各模型同一分母。差值为后者误差减前者误差再除共同分母。按人配对重抽 2000 次，取 95% 分位区间，种子先平均，固定拟合人、三种子、掩码和乱序，未校正多项比较。低于零的技能表示比拟合均值差。

固定岭 α=1，训练侧逐列标准化、每块训练平均平方范数归一到 1。fixed 块等权。cv 在拟合人中以固定随机种子 819 分五折，每折重新估计标准化和归一化参数，选择平均验证人 MSE 最低的 Z 核权重。零权重直接删除 Z，其余按核权重的倒数对各块系数施加岭罚，等价于先将各块乘以权重平方根再做单位岭。保留两个既定方案，不根据测试结果二选一。每个种子和读出单独选权，外层相同权重共用预测。*_cv.csv 中 equal、selected 为权重，zero/w02/w10/equal_mse/w50 为各权重对应的拟合侧折外 MSE。

## 特征与对照

- B 是位置块及局部块。位置为电极和秒索引独热，局部为最近单点及四近邻均值，每点五带 log 功率和半秒 log 能量比。距离沿用 physical 的标准电极直线距离除以中位最近邻间距，加绝对秒差。
- bands 的 wide 加第三块，汇总全部可见、同导、同秒异导的六统计均值、计数、空组标志。B+臂及 wide+old_臂用原 Z（末层最近四点与全可见均值，400 维），wide+臂再给 Z 同导及同秒均值（共 800 维）。计数和标志在共享基线中只给一次。
- time 的 energy_mean 是位置加纯能量近邻统计（两半 log 均方及其差，最近与四点均值）。energy0 再加有向能量。dir0 在 B 上加两半 log 均值和有向八统计。dir0+old_臂用原 Z，dir0+臂再给 Z 有向表征（共 1200 维）。有向块按最近四个候选分过去、未来、同秒，给各组均值及未来减过去，两侧不全则差置零。空组均值为零。共享几何包括各组距离（绝对秒差和空间距离）、两侧距离差、有效数及缺失标志。
- 后缀 1/2/3 是每个目标内置换方向标签的三次重复，保持各组大小，拟合与测试两侧独立随机，同一重复供各臂共用。dir 同时打乱原始块与 Z，onlyZ 固定正确的原始块及几何，只打乱 Z 分组。keep 在原始能量分组中保留同秒，仅置换过去和未来。shuffle 是对应三次的平均误差，未平均预测。*_groups.csv 的 past/future/same/both 为有过去、有未来、有同秒、过去未来同时存在的目标占比，moved 为全置换后分组有变化的目标占比。
