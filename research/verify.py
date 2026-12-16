"""Compare trusted private pilot checkpoints and traces."""
import json
from pathlib import Path
import sys

import numpy as np
import torch


def compare(root):
    def read(run):
        return [json.loads(line) for line in (root/run/"trace.jsonl").read_text().splitlines()]
    def load(run):
        return torch.load(root/run/"last.pt", map_location="cpu", weights_only=False)
    ref = read("base1")
    if len(ref) != 20:
        raise ValueError("incomplete")
    for run in ("base1", "replay", "b", "c"):
        rows = read(run)
        for key in ("batch","step","lr","ema","ctx","reg"):
            if [r[key] for r in ref] != [r[key] for r in rows]:
                raise ValueError((run,key))
        if run == "replay":
            for a,b in zip(ref, rows):
                for k in a.keys()-{"io","seconds","batch"}:
                    torch.testing.assert_close(a[k], b[k], atol=1e-5, rtol=1e-4)
        t = [r["seconds"] for r in rows[2:]]
        print(run, rows[-1]["loss"], np.percentile(t,[50,95]), 2/np.mean(t))
    a,b = load("base1"), load("replay")
    for key in ("model","rng","step","python"):
        tol = 1e-6 if key in ("model","optimizer") else 0
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=tol)
    torch.testing.assert_close(a["optimizer"]["state"], b["optimizer"]["state"], rtol=0, atol=1e-6)
    np.testing.assert_equal(a["numpy"],b["numpy"])
    if a["optimizer"]["param_groups"] != b["optimizer"]["param_groups"]:
        raise ValueError("optimizer groups")
    print("max model delta", max((v-b["model"][k]).abs().max().item() for k,v in a["model"].items()))
    print("unique", len(set(i for r in ref for i in r["samples"])))
    for key in ("q","k","active","clipped","h_limits"):
        print(key, np.mean([r["D"][key] for r in ref]))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
