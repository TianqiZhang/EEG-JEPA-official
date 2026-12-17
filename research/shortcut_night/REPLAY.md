# 受控环境复跑

从本目录读取代码，不在 Git 工作区写入私有产物。以下示例中 CODE 指本目录，BASE 为锁定的历史基线检出，PY 为相应解释器。两地均设 umask 077、OMP_NUM_THREADS=1、MKL_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1。ELC 指 MNE 的 standard_1020.elc，校验值在 cache.py。全部 torch 完整状态仅从受信自有目录读取。

## 训练机

在新的私有运行目录工作。上级需有只读 pool100/manifest.json 及其数组、screen100 的三份 A 和 42-B。令 known 为既有库存审计日志中 18 条 A 的种子、步、原文件 SHA256 三列，空格分隔。将本目录脚本、matrix.json 放到运行目录，PYTHONPATH 指向运行目录和 BASE。历史版 bfa46c8，Python 3.10.18、PyTorch 2.8.0+cu128、NumPy 1.26.4。以下以单个单元为例，按 matrix.json 枚举。先查设备，CUDA_VISIBLE_DEVICES 只给可用卡，单卡依次执行。

```bash
"$PY" night.py
"$PY" panel.py
for seed in 42 137 3072; do "$PY" cache.py "$seed"; done
"$PY" verify.py
"$PY" night.py 42 A 20 test
"$PY" night.py 42 R 20 test
"$PY" night.py 42 R 1000
"$PY" night.py 42 R 4000
"$PY" fixed.py 42
"$PY" diagnose.py pilot 42-A-4000 42-A-0
"$PY" diagnose.py main 42-A-4000 42-A-0
"$PY" probes.py 42-A-4000
"$PY" diagnose.py geo1 42-A-4000
"$PY" diagnose.py geo2 42-A-4000
"$PY" diagnose.py spectral 42-A-4000
"$PY" boundary.py 42-A-4000
"$PY" ledger.py
"$PY" export.py full 42-A-4000
"$PY" export.py student 42-R-4000
```

- 先完成全部种子、全部臂 20 步门检，历史 A 只复算短程。正式按组到 1000 后再延长。训练恢复使用相同命令与未变代码，自动选最后一个完整保存点。每步重播历史 batch 指纹，所有训练随机流由种子和步号重建，Fixed 的保存点均对齐重估时刻。若计算失败先查私有日志和完成标记，不把缺失当零。launch.sh 是原机多卡快捷入口，参数依次为种子、test 或终点和臂列表，从设备 1 顺序分配。queue_night.py 额外提供原机延长与并发诊断入口。重新排队时显式设 NIGHT_DEADLINE 为带时区 ISO 终点，默认沿用原窗口。先单进程跑一次 main 生成 nn.pt，再并发诊断。队列只跳过已有标记，改代码需单独调用各脚本复核或用新的运行目录。
- E1 与 E2 反向共用 main，E2 位置与健康用 probes，E3 用 geo1，扩展用 geo2。每条键为 seed-arm-step。B 的初始状态核查后与 A 共用同种子初始化。值、掩码、训练流、身份映射及检查点都不提交。
- 复跑参考成本按实际耗时见报告。并发时避免多实例同时写同一单元。只取回经许可的本轮私有产物。DEV 数据始终在本机。

## 本机

在原 P01 与 NS01 受控根目录下创建 night 子目录，接收 population.npz、training.json、verified.json、inventory.json、pass、各诊断目录、full、exports 等。将 matrix.json 和校验通过的 standard_1020.elc 放在 night 中。令 PYTHONPATH 含仓库根和 CODE，ELC 指向上述坐标文件。按历史 CPU 环境执行。

```bash
"$PY" -m unittest -v test_night test_analysis
"$PY" -m transfer_night .. 42-A-4000 42-A-0
"$PY" -m transfer_night .. 42-R-4000
"$PY" -m dev main,geo1,spectral,probe 42-A-4000
"$PY" -m summarize . public
```

读出在原抽样上逐人核对 A 的配对数组，新模型严格加载导出的学生。每任务有源权重、输入、层、抽样和代码摘要，点估计与配对区间的单位为百分点。原始输出和个人结果留在私域，仅检查过的聚合结果进入仓库。

## 原机无空卡时的实际延长路径

这次主训练在 1000 步后切换机器。先在已获准、持有同源训练库的主机上建独立权限 700 的本地临时目录。只在许可范围内使用训练池和模型，不把个人文件、缓存、权重或路径进 Git。下面是逻辑步骤，各命令在自己的受控目录执行。已有脚本不会自动向其他主机传输数据。

1. 原机跑 portable.py、replay_masks.py（不带参数）、bridge.py、ledger.py。使用已校验的同一训练数组，改用 portable 中替换人键、记录键后的 manifest 作为备用机运行目录上一级的 pool100 清单。只在获准环境准备原始字节一致的数组、去标识清单、portable/、bridge/、panel.pt、nn.pt、历史 A 和 B 的 full/、坐标和代码。bridge 是 1000 步优化器交接，A 也交接。备用机不使用原始身份表。原机 1000 日志结束后再生成 training.json。
2. 备用机 Python 3.11，NumPy 1.26.3。独立 CPU PyTorch 2.8 执行 replay_masks.py SEED，先核对逐步样本和目标，再核所有 4000 批含删除决策的 SHA256。旧版 2.2 的 NMET 不可直接替代。GPU 训练用独立 PyTorch 2.8.0+cu128，先用 resume_host.py 42 A test 和 resume_host.py 42 R test。重复恢复的第 1001 步专门使用确定性算法和等价的零遮蔽表达式；常规训练恢复原写法。未用 2.2 训练结果。原生 2.2.0+cu121 仅用于通过原窗和并集指标交叉核验的推理。
3. 设置有足够预算的 NIGHT_DEADLINE，在事先确认空闲的卡上执行下列命令。设备列表为示例。每批最多一个计算进程占用一张卡，完成或失败后再发下一项。下游在私有 exports 中使用恢复机的 Ahost，与原 A 分开。附加的固定参考缩放配对从头在同设备环境训练 Anew 和 Fixed，独立编号。可读出特征始终来自模型原始学生。
4. 备用机的诊断按 key 列表批处理，覆盖情况见交付清单。既有单元对应的 JSON 配对标记和 NPZ SHA256 在本地再次核对。恢复重跑前先确认源、代码、环境和标记匹配，缺失或损坏项单独调用 standby.py MODE KEY，保留原目录。主对照历史 A 首末主诊断保留原机结果，Ahost 的 4000 及干预轨迹使用续跑机。CPU 探针和补充对照在原机同一池完成。
5. 在本机受控 night 目录下，原机产物放根目录，续跑机诊断和日志放 backup 子目录，续跑学生权重与摘要放 exports。私有训练日志只需 standby、smoke 各臂的 trace.jsonl 和 done.json，加上原机 portable 计算清单，避免重复拷贝完整状态。摘要读取器在 CPU 探针、备用机、原机间按此顺序选择已存在的同名单元。预测级私有数组与标签不出受控环境。

```bash
# 备用机，任务按实验键展开
"$PY" dispatch.py extend 0,1,2,3
"$PY" recover.py 42-A 42-R 42-G 42-Q 42-RG 42-RQ 42-RMS
"$PY" dispatch.py fixed 0,1,2,3
"$PY" recover.py 42-Anew 42-Fixed
"$PY" dispatch.py main,geo1,spectral,probe 0,1,2,3 42-R-1000 42-R-4000 42-Ahost-4000
# 原机 CPU，替换为全部种子
"$PY" cpu_probe.py 42-A-4000 42-R-1000
"$PY" cpu_probe.py disjoint 42-A-4000 42-R-1000
"$PY" cpu_probe.py triple 42-A-4000 42-R-1000
"$PY" cpu_control.py geo2 42-A-0 42-A-4000
"$PY" cpu_control.py matched 42-A-4000
"$PY" boundary.py --cpu 42-A-4000
# 本机，在受控目录运行
"$PY" -m transfer_night .. 42-Ahost-4000 42-R-4000
"$PY" -m summarize . public
"$PY" -m controls .. public
"$PY" -m accounting . public
"$PY" -m audit . public
"$PY" -m figures public
```

## 补充与交付

- 原机 CPU 的频谱诊断用 `"$PY" cpu_control.py spectral KEY ...`。训练内频谱按设备内同种随机流配对。备用机 recover.py 现同时导出主续跑 2000 步。也可将本轮 standby 保留到本机 backup、复制 matrix.json 至 backup，进入 backup 后调用 `"$PY" -c 'from recover import recover; recover(42,"R",2000)'`，取对应学生到本地 night/exports。
- 历史中点可在本机 night 运行 `"$PY" -m students 42-A-100 42-B-100` 从已验收的全模型提取学生，再执行 transfer_night。完整 DEV 诊断使用 dev main,probe,geo1 加全部历史 A 键，dev spectral 仅首末。E6 逐任务逐步取键见覆盖表。
- 生成公开表时在 summarize 后、figures 前执行 `"$PY" -m decisions public`。图只要求汇总 CSV 和 matplotlib、pandas、NumPy。原机与备用机间 CPU 探针、优先级和复验路径见上文。
- 用 `"$PY" -m coverage_table . public --strict` 逐格核对计划及扩展。若缺项，去掉 --strict 生成带 missing 标记的清单。每个键一份完成记录，elapsed_s 只计模块内部时长，不含队列、加载和部分预处理。
- `"$PY" -m sources . public` 对两项连续 DEV 分层独立重抽，再按来源等权，仅对语义相同的主量出表。

## Fixed 与 Anew 的站内路径

使用相同历史代码和预先核验的正式库目录 ROOT、原始事件根 BIDS。dev 位于站内私有目录，存放 NS01 使用的 records-<摘要>.sqlite。仅四个已准入任务。在原 DEV 私有根运行 `"$PY" -m onsite . digest` 记作 EXPECTED。站内设置 PYTHONPATH 指向本目录和含 dec9293 研究脚本的代码目录。在备用机运行目录执行下列步骤。只在联合摘要相符并且历史对账通过时解释追加组。

```bash
for task in eyes sleep mi words; do "$PY" rebuild_dev.py dev "$ROOT" "$BIDS" "$task"; done
"$PY" onsite.py dev setup
"$PY" onsite.py dev digest
"$PY" students.py 42-A-0 42-A-4000 137-A-0 137-A-4000 3072-A-0 3072-A-4000
"$PY" onsite.py dev "$EXPECTED" 42-A-0 42-A-4000 137-A-0 137-A-4000 3072-A-0 3072-A-4000
for seed in 42 137 3072; do
    "$PY" recover.py "$seed-Anew" "$seed-Fixed"
    "$PY" onsite.py dev "$EXPECTED" "$seed-Anew-1000" "$seed-Anew-4000" "$seed-Fixed-1000" "$seed-Fixed-4000"
done
"$PY" onsite.py dev publish
```

历史首末站内重放后，先在站内执行 `"$PY" -c 'from pathlib import Path; from summarize import transfer; transfer(Path("dev"),Path("dev/public"))'`（预建 dev/public）。仅复制 transfer.csv 到本机 night/onsite，再用 `"$PY" -m merge_onsite public onsite --check` 核对。站内未重复评分的本机历史模型保留原结果。全部完成后在站内执行 `"$PY" onsite_diag.py dev/public`，将 dev/public 的聚合 CSV 加入本机 night/onsite。站内 4000 步 A 另做 main 校准，成对差在同机计算，主表同名单元优先保留本机已核验值。使用不同主机时，前述 coverage_table 在合并前不加 --strict。按以下顺序在本机 night 生成最终表。

```bash
"$PY" -m summarize . public
"$PY" -m accounting . public
"$PY" -m controls .. public
"$PY" -m sources . public
"$PY" -m coverage_table . public
"$PY" -m template_gain . public
"$PY" -m merge_onsite public onsite --strict
"$PY" -m decisions public
"$PY" -m budgets . public
"$PY" -m audit . public
"$PY" -m figures public
```

补充的 aligned.py 通过 dispatch.py aligned 加空闲卡列表及待评估状态键调用。须在全部对应站内诊断结束后重跑 onsite_diag；diagnosed.csv 同时列出独立追加项。aligned 表中的 true_center 是按训练标签校正后的残差余弦，skill 的分母为 zero_loss。RMS/Fixed 通过训练参考面板估反向比例，不读取测试批统计。其他训练臂在同一冻结模板上两侧相减，预测损失应复原原值。

最后在备用机运行 verify_spectrum.py，以及 dispatch.py triple 加卡列表和 27 个末步键（Ahost 和八条新臂 × 三种子），dispatch.py spectral 加卡列表与 42-A-4000、42-B-4000。末步 B 的频谱值及配对优先采用与 A 同设备的校准表。重新生成站内汇总后合并。主清单外的 95 个 aligned 和 27 个 triple 另在 supplement.csv 核对。invariance.csv 为 verify_spectrum 的两行直接输出，复制到 public。

公开结果可单独用 `"$PY" -m check_public public` 核查矩阵、未退化状态、三个种子各层和每一档读出、冻结模板坐标应保持不变的损失。输入可替换为随仓库发布的 results 目录。

补充比较图从公开表生成，命令为 `"$PY" -m comparison public`。

每个有探针输出的运行环境均先计算 template_gain.py，备用机使用 `"$PY" template_gain.py . dev/public`。仅对拥有三个种子的完整格给出汇总。分层 R² 由误差逐层求比再平均，表内的四层平均增益除以四层平均全局误差与其口径不同。

预算允许后补 24 个历史 A 的 DEV 频谱中点，命令同 dev spectral，键取 100/500/1000/2000 三种子。coverage_table 自动输出 dev_extra.csv，独立成表。
