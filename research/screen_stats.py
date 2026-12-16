"""Summarize only verified screen traces. Run at the private screen100 directory."""
import json
import math
from pathlib import Path
import re
from statistics import mean, median, quantiles


def summary(rows,arm,weight):
    if len(rows)!=4000 or not all(r["step"]==i for i,r in enumerate(rows,1)):
        raise ValueError("incomplete")
    seconds = sum(r["seconds"] for r in rows)
    stats = [f"{seconds/60:.2f}",f"{128*len(rows)/seconds:.1f}",
             f"{max(r['peak'] for r in rows)/2**30:.2f}",
             f"{100*mean(r['grad']>1 for r in rows):.2f}",
             f"{mean(r['pred'] for r in rows[-100:]):.5f}"]
    if arm in "CD":
        ratios = [r["reg"]*weight*r[arm]["ratio"]*100 for r in rows]
        if not all(math.isfinite(v) and v>=0 for v in ratios):
            raise ValueError("gradient ratio")
        cuts = quantiles(ratios,n=100,method="inclusive")
        stats.extend([f"{weight:.7g}",str(sum(v>0 for v in ratios)),
                      f"{cuts[4]:.2f} / {median(ratios):.2f} / {cuts[94]:.2f}",
                      f"{median(ratios[-500:]):.2f}"])
    else:
        stats.extend(["—"]*4)
    return " | ".join(stats)


def main():
    log = Path("../screen100.log").read_text().splitlines()
    verified = {}
    for line in log:
        match = re.fullmatch(r"[0-9.]+ verified (42|137|3072) ([ABCD])",line)
        if match:
            seed,arm = match.groups()
            folder = Path(seed+"-"+arm)
            cfg = json.loads((folder/"config.json").read_text())["cfg"]
            if (cfg["arm"],cfg["seed"])!=(arm,int(seed)):
                raise ValueError("config")
            rows = [json.loads(s) for s in (folder/"trace.jsonl").read_text().splitlines()]
            verified[folder.name] = summary(rows,arm,cfg["weight"])
    if not verified:
        raise ValueError("no verified arm yet")
    print("""# 100 h 从头筛选 · 训练成本与干预强度

仅列已通过队列核验的 4,000 步训练。计时从每步取数到 GPU 同步，包含 A 校准，不含进程启动、写检查点、核验及下游评测。峰值为 PyTorch 已分配显存。裁剪率为全局梯度范数超过 1 的步数占比。预测损失取最后 100 步均值。

| 种子与臂 | 分钟 | 窗/秒 | GiB | 裁剪 % | 预测损失 | λ | 非零步 | 梯度比 P5 / P50 / P95 (%) | 末 500 步 P50 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for name,line in verified.items():
        print(f"| {name} | {line} |")
    print("""
梯度比为额外项相对该步原损失在 H 处的范数比，含实际 λ 和预热倍率，零值计入分布。非零步按此比值大于零计数。未将 A 的诊断计算计为实际干预。校准依据来自种子 42 的 A，后续不随开发成绩调整。
""")
    weights = json.loads(Path("weights.json").read_text())
    for arm in "CD":
        w = weights[arm]
        if w["weight"] is None:
            print(f"- {arm} 无合格校准。")
        else:
            print(f"- {arm} 从第 {w['start']} 步起连续 20 批，单位梯度比中位数 {w['median']:.7g}，λ 为 {w['weight']:.7g}。")


if __name__=="__main__":
    main()
