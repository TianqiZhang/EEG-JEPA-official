# NS03 复跑手册

[实验设计](../NS03.md) · [队列](queue.json) · [准备报告](../NS03_READY.md)。仅内部研究。代码不注册后台训练服务。不要在版本库或共享包目录下运行数据命令。使用 Python 3.11+，保持断言开启，工作目录为权限 0700 的私有区，`PYTHONPATH` 指向检出的项目根。防止 NumPy、PyTorch 和 BLAS 版本变化造成索引或结果漂移。

## CPU 准备

在代码库可独立运行合成测试，无需实验数据。

```bash
python -m unittest research.ns03.test_ns03 research.ns02.test_ns02 research.ns02.test_ext research.ns02.test_draws research.ns02.test_native
```

私有区沿用 NS02 的只读 db、pool_v1/{2500.json,train.f32} 和 ns02dev 下 eyes、sleep、words、picture 四个 NPZ。ATLAS 指向 C02 full，仅读 fit.tsv、slots.npy、manifest.json、fit.npy。DELIVERY 指向平台交付根，BIDS 指向各来源目录的上级。使用原平台快照，若哈希不符先回查版本。原始数据仍受来源许可和本地访问限制。

以下为**从空的私有 ns03 目录复建**的命令。在已有准备产物上只需运行最后一项核验。全量质控顺序读约 255 GB，应在数据机器 I/O 允许时执行。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ns03/tables
python -m research.ns03.relations
python -m research.ns03.events
python -m research.ns03.evaluate audit
python -m research.ns03.tu_check
python -m research.ns03.atlas_check
python -m research.ns03.pools
python -m research.ns03.preflight
```

tu_check 与 atlas_check 分别核对原始 SHA256 并生成布尔掩码。pools 对掩码验签，生成 plans-v3 的 ix 和 group。B0 的 ix 整除 3 取旧行，余数乘 8 取秒偏移；其余两组直接索引 fit。preflight 核对入选行、组配额、嵌套关系，每组等距读 32 窗检查映射，并复核全部 DEV 文件。它不重新读取整个大文件。母池、掩码或索引变更时必须先解释差异，不能简单刷新登记值。

## 选定计算节点之后

正式打包是附加的准备步骤。每组顺序读一次相应母池，生成连续 float32 NPY，并核对母池哈希、入选波形质控、臂内去重和读回哈希。需保留额外磁盘余量。禁止使用中断的 part 文件，禁止把 Atlas 验证集并入训练。B0 和 B1 各约 21.6 GB，B2 约 71.28 GB。若改用其他服务器，先核查数据使用范围和授权，再决定是否传输私有包，避免复制整个母池。

```bash
python -m research.ns03.stage B0
python -m research.ns03.stage B1
```

只有资源可用且获准开训后才执行后续命令。单进程只使用分配的一张可见卡，独立运行配对种子。先验证一个种子的 B0/B1 显存、吞吐、损失及前 200 步配对指纹，确认无误后再排余下种子。相同命令从 last.pt 续跑，拒绝覆盖完成标记。每 2,000 步保存优化器和随机态，保存全部登记学生终点。局域网传输核对退出状态和字节数。训练启动核对登记、来源元数据、数组头、布局和文件长度，直接只读映射，避免重复全盘扫描。源端打包时记录的摘要仅作来源记录。

```bash
python -m research.ns03.train B0 42
python -m research.ns03.train B1 42
```

其余种子见队列。B2 只在扩池决策后独立打包、训练。评测要求同种子的 B0 完成并核对初始化、代码和终点权重。每个 cell × seed × task 独立调用，init 取配对 B0 的 0 步。frozen 用 CPU，full 用获分配的 GPU。事件前窗、响应窗独立拟合。只在 init、B0、B1 全部六任务三种子两种读出齐全后汇总。包含完整 B2 时用 summary --b2。

```bash
python -m research.ns03.evaluate frozen --cell B1 --seed 42 --task words
python -m research.ns03.evaluate full --cell B1 --seed 42 --task words
python -m research.ns03.evaluate summary
```

只允许审查后发布脱敏汇总。波形、私有索引、参与者映射、抽号、模型、逐人结果和训练日志均留在私域。无确认集入口。


### 四卡配对队列

仅在获准使用四张卡后，从私有目录运行 `python -m research.ns03.paired --gpus 0 1 2 3 --workers 8`。先启动种子 42，首 200 步检查初始化、批次指纹、梯度和损失，再按空闲卡对调度 137、3072。每个种子结束时核对两臂全程指纹。只排 B0/B1，不排扩池和评测。若子进程失败则停止新增调度，排查前先确认幸存进程状态。

## 六任务下游队列

在包含完成标记和学生权重的私有目录使用同一训练版本。只复制六个已登记的开发文件和源端 ns03/dev.json，局域网传输检查命令退出状态、文件长度及数组结构。接收端把开发文件设为只读，使用源端登记标识作为缓存键，不能据此声明接收端逐字节复验。保留测试人隔离和标签抽号检查。源端从头构建的可写文件仍按原流程登记。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research.ns03.run_eval --gpus 0 1 2 3 --cpu 6 --streams 3
```

GPU 空闲时使用上述命令。若首卡正在单独执行视觉词 B0 种子 42 的试跑，追加 `--wait-first`，待该卡释放再启动其余分配到首卡的任务。每个 CPU 进程使用两线程。只读入 init、B0、B1，不调度 B2。已有输出按模型与数据标识复用，未完成的全参任务从已落盘抽号接续。重启前确认无遗留工作进程。所有进程成功后自动汇总 transfer.csv、core.csv。

冻结 54 组齐备后可独立运行 `python -m research.ns03.frozen_report`，在私有 ns03/tables 下生成 frozen_tasks.csv、frozen_families.csv。所有均值为受试者等权 BA 百分数，对照差为百分点。预训练决策仍依赖全参结果。

全参完成后执行 `python -m research.ns03.check_eval`，核对 90 个任务与窗口组合下的全部 1,800 份抽号记录，写出 selection.csv。

## 扩池追问

[独立追加登记](../NS03_SCALE.md)。沿用主比较的私有目录与依赖。在数据机上运行 `python -m research.ns03.b2_pack`，将标准输出写入 ns03/extension.log。只顺序提取 B2 中新增的 517,500 窗。送出 from_b1.npy 的副本至训练机 ns03/data/layout.npy。通过 SSH 管道调用 `from research.ns03.b2_pack import stream; stream(offset)`，从已有字节数续传至训练机 extension.incoming，使用无缓冲读取已完成的行。仅在传输命令成功、文件大小 49,680,000,128 字节、源端 extension.json 和 from_b1.npy 均到位后，将文件改名为 extension.npy。无需回传或接收端整包哈希。

训练机在收到文件头后可调用 `from research.ns03.b2_pack import assemble; assemble()`，日志写入 ns03/assemble.log。使用 B1 本地只读数据和位置掩码恢复原有 B2 行序，逐块检查质控，待增量包关闭并核对布局后再发布 B2.npy、B2.json。若先前中断，须检查并隔离未完成的 B2.pending.npy，勿覆盖完成包。

- `python -m research.ns03.curve --gpu 3` 计算 B1 中间点曲线，重用 0 步与 100k 的已登记输出。
- `python -m research.ns03.scale --gpus 2 0 1 3` 等待 B2 就绪，预热共享映射，在列出的候选卡中仅使用空闲卡，每卡一条轨迹，最多三条。已完成的卡也可接续后续种子。前 200 步用各臂各自的窗口序号及共同遮挡种子复算批次指纹。训练结束后复用原评测入口和原始结果，新增 B2 的 18 组冻结和 600 次抽号级微调。汇总保存在私有 ns03/tables/scale，保留既有主表。

B2 队列完成后运行 `python -m research.ns03.check_eval --scale` 核对 600 次拟合，再运行 `python -m research.ns03.scale_contrasts` 生成 B2−B0 和两种读出下扩池差的事后对照。两者均在私有目录使用已有结果，不新增评分。仅发布 tables/scale 内跨人汇总。

## B2 曲线与统一门控读出

[比较设计](../NS03_READOUT.md)。在相同的私有工作区执行。下方给出四卡示例，按实际空闲卡修改。两组 GPU 命令顺序运行，使用四张卡前均需单独确认资源空闲。需保留 B1 曲线及原 init、B0、B1、B2 全参和冻结岭回归输出。

```bash
python -m research.ns03.curve --arm B2 --gpu 0 1 2 3
python -m research.ns03.paired_report frozen
python -m research.ns03.paired_report full
python -m research.ns03.readout --gpus 0 1 2 3 --streams 3
python -m research.ns03.paired_report heads
```

对照表中 ridge 为旧冻结岭回归，fixed 为冻结门控，last1 为末块更新，full 为旧全参门控。init 随读出规则变化。expansion 表示同一种读出下 B2−B1，两种读出之间的交互按名称从左减右。duration 表的 interaction 是相应时间段 B2 的 BA 变化减去 B1 的 BA 变化。后缀 pre 为前窗，post_minus_pre 为响应窗结果减去前窗。仅发布跨人汇总，不输出试次和逐人分数。
