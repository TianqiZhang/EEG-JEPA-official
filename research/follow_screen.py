"""Bounded read-only SSH collection of verified screen endpoints. Local development scoring."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch

from research.eyes import score
from research.train import EEGJEPA
from research.transfer import EVAL, interval, scores

RUNS = [f"{s}-{a}" for s in (42,137,3072) for a in ("ABCD" if s==42 else "ACD")]
TASKS = {"eyes":"睁闭眼","mi":"左右手","erp":"视觉 ERP","sleep":"睡眠"}
BASE = "tianqi-jepa/r01"


@torch.no_grad()
def evaluate(root,path):
    weights = torch.load(path,map_location="cpu",weights_only=True)
    net = EEGJEPA().eval().context_encoder
    if not all(k.startswith("context_encoder.") for k in weights):
        raise ValueError("student only")
    net.load_state_dict({k.split(".",1)[1]:v for k,v in weights.items()})
    result = {}
    for name in TASKS:
        with np.load(root/name/("mi.npz" if name=="mi" else "pairs.npz")) as data:
            x,fit = data["x"],data["fit"]
        if name=="eyes":
            x = x[:,:,None,None]
        n,_,reps,windows,_,length = x.shape
        for i in range(windows):
            key = name if i==windows-1 else name+"_pre"
            batch = torch.from_numpy(x[:,:,:,i].reshape(-1,19,length//200,200))
            feat = torch.cat([net(t/100)[-1].mean(1) for t in batch.split(4)]).double().numpy()
            if name=="eyes":
                rows = score(feat,fit)
            else:
                people = np.arange(n).repeat(2*reps)
                labels = np.tile(np.repeat([0,1],reps),n)
                rows = {}
                for budget in EVAL["labels_per_class"]:
                    r = scores(feat,labels,people,fit.repeat(2*reps),budget)
                    if r is not None:
                        rows[str(budget)] = r["by_person"]
            result[key] = {"curve":{k:float(v.mean()) for k,v in rows.items()},
                           "paired":rows["16"].tolist()}
    return result


def render(data,status):
    lines = ["# 100 h 从头筛选 · 开发读出", "",
             "自动汇总时间为 "+datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")+"。"+status,
             "", "仅列入经过训练脚本核验、下载哈希验证和本机评估的 4000 步学生编码器。"
             "分数为每类 16 个标注的按人等权 BA（%）。主开发任务是睁闭眼和左右手，视觉和睡眠为探索性读出。"
             "未评估确认库。见 [执行登记](SCREEN100.md) 与 [开发登记](DEV.md)。","",
             "| 种子与臂 | 睁闭眼 | 左右手 | 视觉 ERP | 睡眠 |","|---|---:|---:|---:|---:|"]
    for name in RUNS:
        if name in data:
            cells = [f"{data[name][t]['curve']['16']:.2f}" for t in TASKS]
            lines.append("| "+" | ".join([name]+cells)+" |")
    lines.extend(["","## 对同种子 A 的配对差","",
                  "以百分点报告。仅对已成对的种子求均值。按人重采样 5000 次，开发双侧 95% 区间，条件于当前拟合池和种子。种子不齐时不判胜。","",
                  "| 臂 | 已配对种子 | 任务 | 平均差 | 区间 |","|---|---|---|---:|---|"])
    for arm in "BCD":
        seeds = [s for s in ("42","137","3072") if s+"-"+arm in data and s+"-A" in data]
        if not seeds:
            continue
        for t,task in TASKS.items():
            diff = np.stack([np.array(data[s+"-"+arm][t]["paired"])-np.array(data[s+"-A"][t]["paired"]) for s in seeds])
            result = interval(diff,.95)
            lo,hi = result["ci"]
            lines.append(f"| {arm} | {', '.join(seeds)} | {task} | {result['mean']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["","## 各标签预算","",
                  "依次列出每类 4、16、64、256 和全部标注。空缺表示拟合池不足。前窗仅为时间对照。","",
                  "| 种子与臂 | 任务 | 4 | 16 | 64 | 256 | 全部 |","|---|---|---:|---:|---:|---:|---:|"])
    for name in RUNS:
        if name not in data:
            continue
        for k,values in data[name].items():
            label = TASKS[k.removesuffix("_pre")]+("前窗" if k.endswith("_pre") else "")
            curve = values["curve"]
            cells = [f"{curve[b]:.2f}" if b in curve else "—" for b in ("4","16","64","256","all")]
            lines.append("| "+" | ".join([name,label]+cells)+" |")
    return "\n".join(lines)+"\n"


def inventory(conf):
    cmd = ("cd "+BASE+" && tail -1 screen100.log && "
           "grep -E ' verified [0-9]+ [ABCD]$' screen100.log || true; "
           "if test -d screen100/encoders; then sha256sum screen100/encoders/*.pt; fi")
    raw = subprocess.check_output(["ssh","-F",str(conf),"zhaohai_1",cmd],text=True,timeout=60)
    lines = raw.splitlines()
    verified,hashes = set(),{}
    for line in lines:
        m = re.fullmatch(r"[0-9.]+ verified (42|137|3072) ([ABCD])",line)
        if m:
            verified.add(m[1]+"-"+m[2])
        m = re.fullmatch(r"([a-f0-9]{64})  screen100/encoders/([0-9]+-[ABCD])\.pt",line)
        if m:
            hashes[m[2]] = m[1]
    return {k:hashes[k] for k in RUNS if k in verified and k in hashes},lines[:1]==["complete"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("private",type=Path)
    p.add_argument("--hours",type=float,default=12)
    args = p.parse_args()
    os.umask(0o077)
    root = args.private.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("private directory required")
    cache = root/"screen-readouts"
    cache.mkdir(exist_ok=True)
    report = Path(__file__).with_name("SCREEN_RESULTS.md")
    conf = root/"ssh.conf"
    data = {}
    deadline = time.monotonic()+3600*args.hours
    while time.monotonic()<deadline:
        try:
            files,done = inventory(conf)
            print(datetime.now(timezone.utc),list(files),done,flush=True)
            for name,digest in files.items():
                if name in data:
                    continue
                model = cache/(name+".pt")
                if not model.exists():
                    tmp = model.with_suffix(".part")
                    subprocess.run(["scp","-F",str(conf),"zhaohai_1:"+BASE+"/screen100/encoders/"+model.name,
                                    str(tmp)],check=True,timeout=300)
                    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:
                        raise ValueError("transfer hash")
                    tmp.replace(model)
                if hashlib.sha256(model.read_bytes()).hexdigest()!=digest:
                    raise ValueError("changed endpoint")
                scores_path = model.with_suffix(".json")
                if not scores_path.exists():
                    values = evaluate(root,model)
                    temp = scores_path.with_suffix(".tmp")
                    temp.write_text(json.dumps(values,allow_nan=False))
                    temp.replace(scores_path)
                data[name] = json.loads(scores_path.read_text())
                temp = report.with_suffix(".tmp")
                temp.write_text(render(data,"阶段性结果。"))
                temp.replace(report)
            if done and set(data)==set(files) and data:
                temp = report.with_suffix(".tmp")
                temp.write_text(render(data,"当前队列已完成。"))
                temp.replace(report)
                return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            print("connection issue",type(error).__name__,flush=True)
        time.sleep(300)
    raise TimeoutError("monitoring window ended")


if __name__=="__main__":
    main()
