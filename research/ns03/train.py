"""One NS03 trajectory. There is no automatic queue or remote launch."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from research.ns02 import core
from research.train import (EEGJEPA, MASK, NMETTargetSupportCollator, ROOT, StepMasks,
                            fingerprint, schedule, update)
from .common import CH, Q, WORK, digest, sha
from .stage import DATA
from .pools import FIT

GROUPS = [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,),(13,),(14,)]
RUNS = WORK/'runs'


class Mask15(NMETTargetSupportCollator):
    def __init__(self):
        super().__init__(ch_num=len(CH),patch_num=Q['seconds'],**MASK)

    def _sample_topo_pair_rows(self, scale_range):
        n = self._sample_span(len(GROUPS),scale_range,allow_full=False)
        return torch.tensor([r for j in torch.randperm(len(GROUPS))[:n] for r in GROUPS[j]])


class Masks(StepMasks):
    def __init__(self, seed, batch, start, stop):
        self.seed,self.batch,self.start,self.stop = seed,batch,start,stop
        self.collate = Mask15()


def net():
    return EEGJEPA(ch_num=len(CH),seq_len=Q['seconds'])


def build(seed,device):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    m = net().to(device).train()
    patch = m.context_encoder.patch_embedding
    assert not patch.mask_encoding.count_nonzero()
    patch.register_forward_pre_hook(core.exact_zero)
    return m,torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],weight_decay=.05)


def indices(n,seed,start,total,batch):
    """Deterministic permutations including batches spanning two epochs."""
    cursor = start*batch
    epoch = -1
    for _ in range(start,total):
        parts = []
        remaining = batch
        while remaining:
            e,offset = divmod(cursor,n)
            if e!=epoch:
                order = np.random.default_rng([seed,e,303]).permutation(n)
                epoch = e
            take = min(remaining,n-offset)
            parts.append(order[offset:offset+take])
            remaining -= take
            cursor += take
        yield np.concatenate(parts)


def load_data(arm):
    seal = json.loads((DATA/f'{arm}.json').read_text())
    assert seal['arm']==arm and seal['plan']==Q['plans'][arm]
    assert seal['windows']==Q['arms'][arm]
    assert seal['source']==(Q['tu_source'] if arm=='B0' else FIT)
    assert seal['channels']==CH and seal['unit']=='uV/100'
    path = DATA/f'{arm}.npy'
    a = np.load(path,mmap_mode='r')
    assert a.dtype==np.float32 and a.shape==(Q['arms'][arm],15,8,200)
    assert a.flags.c_contiguous and path.stat().st_size==a.offset+a.nbytes
    return a,seal


def revision():
    sources = [Path(__file__),Path(core.__file__),ROOT/'research/train.py',
               ROOT/'masks/nmet.py',ROOT/'research/ns03/common.py',ROOT/'research/plan.json',
               ROOT/'research/ns03/stage.py',ROOT/'research/ns03/pools.py',
               *sorted((ROOT/'models').glob('*.py'))]
    return sha(''.join(map(digest,sources)).encode())


def trace_hashes(path,steps):
    trace, stream = hashlib.sha256(),hashlib.sha256()
    with path.open('rb') as f:
        for k in range(1,steps+1):
            line = f.readline()
            row = json.loads(line)
            assert row['step']==k and np.isfinite(row['loss'])
            trace.update(line)
            stream.update(bytes.fromhex(row['batch']))
        assert not f.read(1)
    return trace.hexdigest(),stream.hexdigest()


def train(arm,seed,workers):
    data,seal = load_data(arm)
    model,opt = build(seed,'cuda')
    total,batch = Q['steps'],Q['batch']
    cfg = dict(arm=arm,seed=seed,init=fingerprint(*model.state_dict().values()),
               data=seal,queue=Q,code=revision(),torch=str(torch.__version__))
    folder = RUNS/f'{arm}.{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'complete.json').exists():
            raise FileExistsError('finished run')
        last = folder/'last.pt'
        cursor = core.load(last,cfg,model,opt) if last.exists() else 0
        config = folder/'config.json'
        if config.exists():
            assert json.loads(config.read_text())==cfg
        else:
            core.write(config,cfg)
        if cursor==0:
            core.write(folder/'student-0.pt',model.context_encoder.state_dict(),True)
        masks = Masks(seed,batch,cursor,total)
        opts = dict(multiprocessing_context='spawn',prefetch_factor=4) if workers else {}
        loader = torch.utils.data.DataLoader(masks,batch_size=None,num_workers=workers,
            generator=torch.Generator().manual_seed(seed),**opts)
        trace = folder/'trace.jsonl'
        if trace.exists():
            with trace.open('rb+') as f:
                for i in range(cursor):
                    assert json.loads(f.readline())['step']==i+1
                pos=f.tell()
                tail=f.read()
                if tail:
                    (folder/f'interrupted-{time.time_ns()}').write_bytes(tail)
                    f.truncate(pos)
        else:
            assert cursor==0
        with trace.open('a') as f:
            pairs = zip(indices(len(data),seed,cursor,total,batch),loader,strict=True)
            for i,(ix,(k,c,t)) in enumerate(pairs,cursor+1):
                assert i==k
                x = torch.from_numpy(data[ix]).cuda()
                metrics = update(model,opt,x,c.cuda(),t.cuda(),schedule(i,total),
                                 'A',0,seed*10**7+i*10+2,True)
                torch.cuda.synchronize()
                row = dict(step=i,clock=time.time(),samples=ix.tolist(),
                           batch=fingerprint(torch.from_numpy(ix),c,t),**metrics)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                if i in Q['milestones']:
                    core.write(folder/f'student-{i}.pt',model.context_encoder.state_dict(),True)
                if i%2000==0 or i==total:
                    core.save(last,cfg,model,opt,i)
                if i%200==0:
                    print(i,metrics['loss'],flush=True)
        assert (folder/f'student-{total}.pt').exists()
        cfg['weights'] = {str(step):digest(folder/f'student-{step}.pt')
                          for step in Q['milestones']}
        cfg['trace'],cfg['stream'] = trace_hashes(trace,total)
        core.write(folder/'complete.json',cfg)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=Q['arms'])
    parser.add_argument('seed',type=int,choices=Q['seeds'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('require assertions and exactly one assigned GPU')
    train(args.arm,args.seed,args.workers)
