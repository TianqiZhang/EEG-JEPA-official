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


REMOTE = r"""
import sys,hashlib,json,re
from pathlib import Path
known = set(sys.argv[1:])
lines = Path("screen100.log").read_text().splitlines()
verified = set()
for line in lines:
    m = re.fullmatch(r"[0-9.]+ verified (42|137|3072) ([ABCD])",line)
    if m:
        verified.add(m[1]+"-"+m[2])
out = sys.stdout.buffer
for key in sorted(verified):
    buf = (Path("screen100/encoders")/(key+".pt")).read_bytes()
    size = 0 if key in known else len(buf)
    out.write((json.dumps([key,hashlib.sha256(buf).hexdigest(),size])+"\n").encode())
    if size:
        out.write(buf)
out.write(json.dumps(lines[-1:]==["complete"]).encode())
"""


def inventory(conf,cache):
    """One SSH session for verification and all missing endpoints. No SCP or retry."""
    known = [k for k in RUNS if (cache/(k+".pt")).is_file()]
    cmd = "cd "+BASE+" && python3 - "+" ".join(known)
    raw = subprocess.check_output(["ssh","-o","ConnectionAttempts=1","-F",str(conf),
                                   "zhaohai_1",cmd],input=REMOTE.encode(),timeout=600)
    hashes = {}
    i = 0
    while raw[i:i+1]==b"[":
        end = raw.index(b"\n",i)
        key,digest,size = json.loads(raw[i:end])
        i = end+1
        if (key not in RUNS or key in hashes or not re.fullmatch("[0-9a-f]{64}",digest)
                or type(size)!=int or size<0 or (size==0)!=(key in known) or i+size>len(raw)):
            raise ValueError("invalid endpoint header")
        model = cache/(key+".pt")
        data = raw[i:i+size] if size else model.read_bytes()
        i += size
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError("endpoint checksum")
        if size:
            temp = model.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(model)
        hashes[key] = digest
    done = json.loads(raw[i:])
    if type(done)!=bool or not set(known)<=set(hashes) or (done and not hashes):
        raise ValueError("inconsistent inventory")
    return {k:hashes[k] for k in RUNS if k in hashes},done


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
    snapshot = cache/"verified-snapshot.json"
    deadline = time.monotonic()+3600*args.hours
    while time.monotonic()<deadline:
        # Delay even on restart. Any connection failure stops this collector.
        time.sleep(7200)
        if time.monotonic()>=deadline:
            break
        files,done = inventory(conf,cache)
        print(datetime.now(timezone.utc),list(files),done,flush=True)
        state = json.dumps([files,done])
        if snapshot.exists() and snapshot.read_text()==state and report.exists():
            if done:
                return
            continue
        data = {}
        for name in files:
            model = cache/(name+".pt")
            scores_path = model.with_suffix(".json")
            if not scores_path.exists():
                values = evaluate(root,model)
                temp = scores_path.with_suffix(".tmp")
                temp.write_text(json.dumps(values,allow_nan=False))
                temp.replace(scores_path)
            data[name] = json.loads(scores_path.read_text())
        if data:
            temp = snapshot.with_suffix(".tmp")
            temp.write_text(state)
            temp.replace(snapshot)
            temp = report.with_suffix(".tmp")
            temp.write_text(render(data,"当前队列已完成。" if done else "阶段性结果。"))
            temp.replace(report)
        if done:
            return


if __name__=="__main__":
    main()
