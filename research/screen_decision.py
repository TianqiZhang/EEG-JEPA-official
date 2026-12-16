"""Summarize matched endpoint draws, conditional on the frozen development split."""
import json
from pathlib import Path
import sys

import numpy as np

from research.follow_screen import RUNS,TASKS


def assess(data):
    if not data or not set(data)<=set(RUNS):
        raise ValueError("unknown endpoint")
    checks = {"eyes":13,"mi":12,"erp":4,"sleep":16,"mi_pre":12,"erp_pre":4}
    for key,values in data.items():
        if set(values)!=set(checks) or key.split("-")[0]+"-A" not in data:
            raise ValueError("incomplete task coverage or baseline")
        for task,n in checks.items():
            result = values[task]
            arr = np.asarray(result["paired"],dtype=float)
            if (arr.shape!=(20,n) or not np.all((arr>=0)&(arr<=100))
                    or not np.isclose(arr.mean(),result["curve"]["16"],atol=1e-9,rtol=0)):
                raise ValueError("invalid scores")
    lines = ["# 开发筛选判据与抽样敏感性","",
             "以 100 h 降级设计的两个主任务为准。C、D 各需三个配对种子，两个任务的种子均值均须达到 +1 pp。"
             "仅检查点估计门槛。B 是单种子基线检查。确认库保持封存。",""]
    table = ["| 配对 | 开发任务 | 平均差 (pp) | 20 次抽样的 P10 至 P90 |",
             "|---|---|---:|---:|"]
    for arm in "BCD":
        gains = []
        for seed in ("42","137","3072"):
            key = seed+"-"+arm
            if key not in data:
                continue
            row = []
            for task,label in TASKS.items():
                a = np.array(data[seed+"-A"][task]["paired"])
                delta = (np.array(data[key][task]["paired"])-a).mean(1)
                row.append(delta.mean())
                lo,hi = np.quantile(delta,[.1,.9])
                table.append(f"| {key} − A | {label} | {delta.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            gains.append(row)
        if arm=="B":
            continue
        if len(gains)<3:
            lines.append(f"- {arm} 已配对 {len(gains)}/3，证据不足。")
        else:
            x,y = np.mean(gains,axis=0)[:2]
            verdict = "达到数值门槛，须复核时钟、成本与对照" if min(x,y)>=1 else "未达到两族联合门槛，不支持按此结果扩算"
            lines.append(f"- {arm} 睁闭眼 {x:+.3f} pp，左右手 {y:+.3f} pp。{verdict}。")
    lines += ["","每类 16 个标注。先按测试人等权平均，列出标签抽样之间的分位数。"
              "分位数描述抽样敏感性，按人的置信区间见[开发读出](SCREEN_RESULTS.md)。"
              "各任务完整测试人数分别为 13、12、4、16。每人在每类的试次数相同，因此全池 BA 与按人 BA 相同。"
              "左右手的提示与事件时钟仍有歧义，不能以此单独支持运动想象迁移。","",*table]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cache = Path(sys.argv[1])
    print(assess({name:json.loads((cache/(name+".json")).read_text())
                  for name in RUNS if (cache/(name+".json")).exists()}),end="")
