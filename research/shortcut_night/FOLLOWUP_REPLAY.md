# 冻结复核的受控复跑

以 [夜间复跑说明](REPLAY.md) 的本机 night 私有目录为工作目录。只使用已经存在的导出与可信完整保存点，不执行其中的训练命令。源码取本次提交，CODE 为仓库内 research/shortcut_night 的绝对路径，REPO 为仓库根，PY 为解释器。实测 CPU、Python 3.12.16、NumPy 2.2.6、PyTorch 2.15.0、h5py 3.16.0。

- 上级有 P01 manifest、眼与睡眠的 pairs.npz 和 ns01_data.DB 指定摘要的 records SQLite。ROOT 指正式 datasets，BIDS 指含 on003602 子目录的只读原始库根，使用该库 participants.tsv 和关联 events.tsv。数据详情见 [P01X 库存](../P01X_REVIEW.md)。
- 工作目录需保留 matrix.json、standard_1020.elc、population.npz、旧 transfer 逐人数组、exports 的学生及摘要、full 的初始化及摘要。backup/standby 下需有三种子 × A、G、Q、R、RMS、RQ、RG 的 step-4000.pt，A 对应 Ahost。完整反序列化只用于本项目可信私有保存点。
- review 必须是新目录或同一次执行的中断恢复。旧的重叠名单和特征不应混入不同版本。以下先生成两套入组名单，再重建严格集使两者剔除集合相同。宽松表和严格表有共同样本。

```bash
set -eu
umask 077
export PYTHONPATH="$REPO:$CODE" ELC="$PWD/standard_1020.elc"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p review/tables
"$PY" -m unittest test_guard test_night test_analysis
for d in on003602 on006040 nm000114; do
    "$PY" -m guard_data "$ROOT" "$BIDS" "$d" strict
    "$PY" -m guard_data "$ROOT" "$BIDS" "$d" wide
done
"$PY" -m guard_data "$ROOT" "$BIDS" nm000114 strict
"$PY" -m guard_audit
set -- eyes sleep nm000114 nm000114_wide on003602_wide on006040_wide
"$PY" -m guard_encode "$@"
"$PY" -m guard_score "$@"
"$PY" -m guard_duration
"$PY" -m physical eyes sleep
"$PY" -m physical_score eyes sleep
"$PY" -m guard_mechanism
"$PY" -m guard_padding
```

仅 review/tables 里审核过的聚合 CSV 可进入 followup。编码器推理用 eval，输入单位 µV 除以 100。原眼、睡眠数据和划分逐字节检查。审计核对完整保存点的学生与导出逐参数相等。眼和睡眠的 F、Z12 和 H12 原读出在三种子四组上逐人核对 20 抽均值。物理目标的测试覆盖了修改隐藏原波形不影响学生，以及仅可见近邻、分人交叉拟合、拟合侧标准化与核权重。完整波形相同只按原始 19×6000 float32 字节判定。

## 表的读法

- 分类单位为 BA 百分数，差为百分点。每人两类等量。所有区间先平均抽样与种子，再以人或家为单位配对重抽 2000 次，报告 95% 分位区间，固定现有种子、训练集、读出抽样和掩码，未校正多重比较。s42、s137、s3072 为各自点估计。omit 行留空的种子未参与。单侧模板统计无跨人区间。
- duration 的 A 在 1000 步取历史 A，另两步取 Ahost。change 为 4000 减 1000。外部库未选步。分类各库文件名带 wide 表示压力测试。direct 只用原眼拟合侧训练，采用同一标准化原始岭，包括此处的 F。order 表示闭眼分数比同人睁眼分数高的比例，平分计半，不等于单窗分类。
- Z12 用完整学生末层 570 个 token 均值、训练样本标准化原始岭。F 及融合按 ns01 的单位平均对角核，每块等权，α=1。bands 为每导五带，blocks 为按时间串接的 15 份五带。以这两个前缀开头的带后缀数值均是相对该谱基线的变化，显式 minus 进一步配对相减。res 表示加入交叉拟合残差，only 为残差独立分类，raw_G 为直接加入 G，projection 为同一谱的高斯随机线性投影，noise 为独立高斯噪声，均 200 维。alpha2 对应两块等权融合时只保留原核项。
- physical 的 position 只有位置，local 再加近邻统计，臂名为位置加表示，plus 为三块。各目标用拟合侧均值与标准差归一，技能为 1 减测试平方误差之和除以测试目标相对拟合均值的平方和，bands 先汇总五带标准化误差再取比。各人等权，配对差共用分母。alpha15 为 α=1.5。负值表示劣于拟合均值。
- mechanism 的 template_rms、direction 用拟合侧，projection、gain、total 用测试侧。gain 为相对全局均值改用通道均值减少的 MSE，total 为全局均值 MSE。mean 为四层均值。padding 为拟合侧干预，original 表示不替换填充。两张表均以模型自身原信号的中心化通道模板为参照。
