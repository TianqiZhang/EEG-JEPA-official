# NS02 私域复跑

使用隔离的本机新目录，不在 Git 写缓存。运行解释器 PY 为 3.11，PyTorch 2.2.0+cu121、NumPy 1.26.3、SciPy 1.12.0、h5py、mne。REPO 指向本次代码，PLATFORM 为只读 EEG 平台根，BIDS 为原始任务数据根，MM 为 EEGMMIDB 1.0.0 根。只用有权限的输入。在空目录复制授权索引文件为 db，摘要与 [锁定](../NS02_LOCK.md) 相同。训练使用单一的 19 导平台池，两个额外 LaBraM 根 LEGACY 和 NEW 仅作库存核对。

```bash
umask 077
export PYTHONPATH="$REPO" DELIVERY="$PLATFORM/datasets"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p kernels mpl
export PYTORCH_KERNEL_CACHE_PATH="$PWD/kernels" MPLCONFIGDIR="$PWD/mpl"
"$PY" -m unittest research.ns02.test_ns02
"$PY" -m research.ns02.inventory "$LEGACY" "$NEW"
"$PY" -u -m research.ns02.pack > pack.log 2>&1 &
```

先核验空闲卡和剩余空间，数据至少 1,280 窗后可独立运行 bench 做吞吐测试。release 在首批阵列创建后运行，等待三个前缀，逐个全量读回、验摘要与重叠并原子发布。满 100 h 后在空闲卡运行 verify，检查成功才进入调度。失败的工程检查目录应保留，另用干净检查目录重试。首次四条使用原预取。正式 A0.42 满 150 步后运行 feed 比对深预取指纹，后续新进程自动使用已验证预取。训练实现从原 runner 移到字节完全相同的 core，保留原断点配置检查。每次正式重新启动主调度仅运行一个 dispatch，跳过 complete，按 last.pt 恢复并保留日志尾段，输入、代码、总步数和初始权重不一致则拒绝恢复。调度不抢占，失败项留在日志，排除原因后按原标签重试。若打包耗尽而容量不足，按协议重登记实际档位并重算封存摘要，禁止以缺窗数组当满池。

```bash
"$PY" -u -m research.ns02.release > seal.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 "$PY" -u -m research.ns02.runner verify
"$PY" -u -m research.ns02.dispatch > dispatch.log 2>&1 &
"$PY" -u -m research.ns02.feed
"$PY" -m research.ns02.progress
```

开发任务只用训练机可见的授权输入重建。rebuild 用历史 5290 快照和原任务脚本，重新校验逐窗与时钟。extra 以下各条独立，motor short 仅在原任务不足时运行。采样和主次见 [额外登记](../NS02_DEV.md)。核查所有输入摘要后评测。

```bash
"$PY" -m research.ns02.rebuild "$PLATFORM" "$BIDS"
"$PY" -m research.ns02.extra motor "$MM"
"$PY" -m research.ns02.extra motor "$MM" short
for t in alternate covid laser picture icu; do
    "$PY" -m research.ns02.extra "$t" "$DELIVERY" "$BIDS"
done
"$PY" -m research.ns02.tasks frozen
CUDA_VISIBLE_DEVICES=0 "$PY" -m research.ns02.tasks adapt
"$PY" -m research.ns02.results
```

tasks 只运行已有权重和数据，按输出锁去重，可在独立进程上复用。frozen 用 CPU，末尾追加 watch 表示每三分钟查新权重。adapt 必须在已空闲的训练卡上单卡执行，extended 加入额外任务和可选预算。所有含输入、权重或逐人分数的文件只留在私域，tables 中仅审核通过的汇总进入仓库。

使用 research.ns02.audit 在私域生成实测训练曝光、输入审计和已完成适配成本。仅在相应 lanes 全部完成后，用 CUDA_VISIBLE_DEVICES 指向该卡，运行 python -m research.ns02.after extended；该入口同时检查 complete 标记和显卡空闲。以旧代码运行过的 gap 间隙探测已禁用。

## NS02 独立复核补充

用原 A 队列工作目录，确认三个空闲设备，分别给三个进程配置 CUDA_VISIBLE_DEVICES。每个序号只启动一次，旧适配文件只核对摘要并复用。原始 900 次适配成本以补充前的已提交表为准，补充期间不覆盖原表。NEW 和 LEGACY 对应共享数据说明中的两个只读池，VOCAB 是定义 standard_1020 的源文件。

```bash
"$PY" -m unittest research.ns02.test_draws
"$PY" -m research.ns02.capacity "$NEW" "$VOCAB"
"$PY" -m research.ns02.capacity "$LEGACY"
for rank in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$((rank+1)) "$PY" -u -m research.ns02.draws "$rank" 3 > "supplement-$rank.log" 2>&1 &
done
wait
"$PY" -m research.ns02.draws summary
```

汇总校验适配与冻结文件中的权重摘要。draw_detail 为每抽三种子配对差及均值，draw_summary 使用从 0 开始的半开抽号区间。统计只对测试人配对重抽，另列以总体分母计算的抽号均值标准差、种子均值标准差及去掉二者主效应后的残差均方根，三者平方和等于全部种子与抽号组合的方差。残差含交互及未分离的优化随机性。
