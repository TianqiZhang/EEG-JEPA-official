"""Single-device engineering runs on audited fixed19 arrays, no implicit test access."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from masks.nmet import NMETTargetSupportCollator
from models import EEGJEPA, compute_structured_latent_loss
from models.eeg_jepa import indices_to_binary_mask
from research.objectives import extra
from research.pool import Pool

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/"research/plan.json").read_text())
MASK = dict(npred=10, target_mask_ratio=PLAN["mask_ratio"],
            nmet_base_primitive_probs=(.5,.25,.25), temporal_mask_scale=(.25,.6),
            temporal_channel_scale=(.45,.9), channel_mask_scale=(.1,.35),
            channel_time_scale=(.6,1.), full_channel_prob=.15,
            topo_pair_prob=.1, full_topo_pair_prob=.05)


class StepMasks(torch.utils.data.Dataset):
    """The fixed19 collator depends on shape and validity, never on EEG values."""
    def __init__(self, seed, batch, start, stop):
        self.seed, self.batch, self.start, self.stop = seed, batch, start, stop
        self.collate = NMETTargetSupportCollator(**MASK)

    def __len__(self):
        return self.stop-self.start

    def __getitem__(self,index):
        step = self.start+index+1
        torch.random.default_generator.manual_seed(self.seed*10**7+step*10+1)
        _, c, y = self.collate([torch.zeros(1)]*self.batch)
        return step,c[0],y[0]


def mask_stream(seed,batch,cursor,stop,workers):
    if not workers:
        return None
    loader = torch.utils.data.DataLoader(
        StepMasks(seed,batch,cursor,stop), batch_size=None, num_workers=workers,
        generator=torch.Generator().manual_seed(seed), multiprocessing_context="spawn",
        prefetch_factor=2)
    return iter(loader)


def schedule(step, total):
    p = step/total
    warm = PLAN["lr_warmup_fraction"]
    peak, end = PLAN["lr_peak"], PLAN["lr_end"]
    lr = (peak*p/warm if p <= warm else
          end + .5*(peak-end)*(1+math.cos(math.pi*(p-warm)/(1-warm))))
    start, stop = PLAN["ema"]
    return dict(lr=lr, ema=start+(stop-start)*(step-1)/max(total-1,1),
                ctx=PLAN["context_weight"]*min(1,p/PLAN["context_warmup_fraction"]),
                reg=min(1,p/PLAN["regularizer_warmup_fraction"]))


def fingerprint(*xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def update(model, opt, x, ctx, tgt, cfg, arm, weight, seed, bf16=False,
           calibration=False, upstream=False):
    mask = indices_to_binary_mask(tgt, *x.shape[:3])
    opt.param_groups[0]["lr"] = cfg["lr"]
    opt.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        if upstream:
            outputs = model(x, ctx, tgt, mask)
        else:
            outputs, h, _ = model(x, ctx, tgt, mask, research_features=True)
    outputs = [[v.float() for v in group] for group in outputs]
    torch.manual_seed(seed+1)
    reg = cfg["reg"] if arm != "B" else 0.
    vc = PLAN["predictor_vcreg"]
    loss, pred, context, stats = compute_structured_latent_loss(
        *outputs, ctx, tgt, x.shape[2], cfg["ctx"], lambda_var=reg*vc["variance"],
        lambda_cov=reg*vc["covariance"], return_stats=True)
    log = dict(pred=pred, context=context, vc=stats["l_reg"])
    if calibration or weight:
        valid = torch.ones_like(ctx, dtype=torch.bool)
        norm = torch.autograd.grad(loss, h, retain_graph=True)[0].float().norm()
        for name in ("C","D") if calibration else (arm,):
            term, metrics = extra(name, h.float(), outputs[0][-1], valid, seed+2)
            grad = torch.autograd.grad(term, h, retain_graph=True)[0].float().norm()
            log[name] = dict(**metrics, term=term.item(), grad=grad.item(),
                             ratio=(grad/norm).item())
            if not calibration:
                loss = loss + weight*cfg["reg"]*term
    if not torch.isfinite(loss):
        raise FloatingPointError("loss")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    model.update_target_encoder(cfg["ema"])
    return dict(**log, loss=loss.item(), grad=grad.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=list("ABCD"), default="A")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--weight", type=float, default=0.)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--stage",choices=["pilot","benchmark","smoke","screen","repeat","screen100"],default="pilot")
    parser.add_argument("--memory-fraction",type=float,default=None)
    parser.add_argument("--mask-workers", type=int, default=0)
    args = parser.parse_args()
    if args.memory_fraction is not None:
        if args.device != "cuda" or not 0 < args.memory_fraction <= 1:
            parser.error("invalid CUDA allocation cap")
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    os.umask(0o077)
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (args.calibrate and args.arm != "A"):
        parser.error("use private output and calibrate on A only")
    if args.weight < 0 or (args.weight and args.arm in "AB") or (args.bf16 and args.device != "cuda"):
        parser.error("invalid weight or precision")
    out.mkdir(exist_ok=args.resume)
    pool = None
    if args.stage == "pilot":
        data = np.load(args.data, mmap_mode="r")
        if data.shape != (24,19,30,200) or data.dtype != np.float32 or not 1 <= args.batch <= 16:
            parser.error("expected private 24-window pilot")
        train = torch.tensor(data[:16])
        digest = fingerprint(train)
    else:
        benchmark = args.stage == "benchmark"
        stage = "smoke" if benchmark else args.stage
        if stage=="screen100":
            run = dict(hours_target=100,steps=4000,seeds=[42,137,3072],
                       arms="ABCD" if args.seed==42 else "ACD")
        else:
            run = next(r for r in PLAN["runs"] if r["name"]==stage)
        if (args.device!="cuda" or args.batch not in (64,128,256)
                or args.seed not in run["seeds"] or args.arm not in run["arms"]
                or (args.arm in "CD" and not args.weight)):
            parser.error("check GPU, batch, seed, intervention weight and stage")
        args.steps = 520 if benchmark else run["steps"]
        pool = Pool(args.data,run["hours_target"])
        if stage=="screen100" and (args.batch!=128 or len(pool.data)!=12000 or len(pool.groups)!=718):
            parser.error("screen100 requires the original 718 groups and batch 128")
        digest = pool.digest
    cfg = dict(plan=PLAN, mask=MASK, train=digest, torch=str(torch.__version__),
               git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
               **{k:v for k,v in vars(args).items() if k not in ("out","data","until","resume")})
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = EEGJEPA().to(args.device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=.05)
    collate = NMETTargetSupportCollator(**MASK)
    cursor = 0
    if args.resume:
        state = torch.load(out/"last.pt", map_location="cpu", weights_only=False)
        if cfg != state["cfg"]:
            raise ValueError("changed contract")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        cursor = state["step"]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        del state
        # Retain interrupted rows separately, then continue from the durable optimizer step.
        trace = out/"trace.jsonl"
        lines = trace.read_bytes().splitlines(keepends=True)
        if len(lines)<cursor or any(json.loads(line)["step"]!=i for i,line in enumerate(lines[:cursor],1)):
            raise ValueError("incomplete durable trace")
        if len(lines)>cursor:
            (out/f"interrupted-{time.time_ns()}.jsonl").write_bytes(b"".join(lines[cursor:]))
            (out/"trace.tmp").write_bytes(b"".join(lines[:cursor]))
            (out/"trace.tmp").replace(trace)
    else:
        (out/"config.json").write_text(json.dumps(dict(cfg=cfg, argv=sys.argv,
            init=fingerprint(*model.state_dict().values()), python=sys.version, numpy=np.__version__,
            cuda=torch.version.cuda, device=torch.cuda.get_device_name() if args.device=="cuda" else "cpu",
            visible=os.environ.get("CUDA_VISIBLE_DEVICES")), indent=2))
        torch.save(model.state_dict(), out/"init.pt")
    stop = args.until or args.steps
    if not cursor < stop <= args.steps:
        parser.error("invalid stop")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    masks = mask_stream(seed,args.batch,cursor,stop,args.mask_workers)
    with (out/"trace.jsonl").open("a") as f:
        for step in range(cursor+1, stop+1):
            t = time.perf_counter()
            stream = seed*10**7 + step*10
            if pool is None:
                ix = torch.randperm(len(train), generator=torch.Generator().manual_seed(stream))[:args.batch]
                windows = train[ix]
            else:
                ix, windows = pool.sample(stream,args.batch)
            if masks is None:
                torch.manual_seed(stream+1)
                x, c, y = collate(list(windows))
            else:
                fetched, ctx, tgt = next(masks)
                if fetched != step:
                    raise RuntimeError("mask prefetch cursor")
                x,c,y = windows,[ctx],[tgt]
            io = time.perf_counter()-t
            sched = schedule(step, args.steps)
            log = update(model, opt, x.to(args.device)/100., c[0].to(args.device),
                         y[0].to(args.device), sched, args.arm, args.weight, stream+2,
                         args.bf16, args.calibrate and
                         (args.stage!="screen100" or (step-1)%200<20))
            if args.device == "cuda":
                torch.cuda.synchronize()
                log["peak"] = torch.cuda.max_memory_allocated()
            row = dict(step=step, batch=fingerprint(ix,c[0],y[0]), samples=ix.tolist(),
                       targets=y[0].numel(), **sched, **log, io=io, seconds=time.perf_counter()-t)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if step in (100,500,1000,2000,stop) or step % 2000 == 0:
                torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                           cfg=cfg, step=step, python=random.getstate(), numpy=np.random.get_state(),
                           rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()
                           if args.device=="cuda" else None), out/"next.pt")
                (out/"next.pt").replace(out/"last.pt")
                os.link(out/"last.pt", out/f"step-{step}.pt")


if __name__ == "__main__":
    main()
