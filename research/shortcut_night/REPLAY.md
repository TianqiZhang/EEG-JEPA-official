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
