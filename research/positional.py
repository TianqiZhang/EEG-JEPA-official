"""Fixed-position permutation control for the matched delayed intervention."""
import json
from pathlib import Path
import sys
import torch
from research.train import Pool, EEGJEPA, indices_to_binary_mask, mask_stream
from research.objectives import paired, supply


def derange(position,seed):
    # At most one token per window and position. Cycle windows after random ordering.
    g = torch.Generator(device=position.device).manual_seed(seed)
    order = (position.double()+torch.rand(position.shape,device=position.device,generator=g)).argsort()
    _,counts = torch.unique_consecutive(position[order],return_counts=True)
    stop = counts.cumsum(0)
    other = order.roll(-1)
    other[stop-1] = order[stop-counts]
    ok = order!=other
    return order[ok],other[ok]


@torch.no_grad()
def run(manifest,checkpoint):
    torch.cuda.set_per_process_memory_fraction(.30)
    pool = Pool(manifest,100)
    state = torch.load(checkpoint,map_location="cpu",weights_only=False)
    if state["contract"]["train"]!=pool.digest or state["cursor"]!=300:
        raise ValueError("checkpoint mismatch")
    nets = {}
    for name in "ACD":
        net = EEGJEPA()
        net.load_state_dict(state[name]["model"])
        nets[name] = net.cuda().eval()
    del state
    for i,c,t in mask_stream(7,128,2340,2360,6):
        seed = 7*10**7+i*10
        _,x = pool.sample(seed,128)
        x,c,t = x.cuda()/100,c.cuda(),t.cuda()
        mask = indices_to_binary_mask(t,*x.shape[:3])
        row = {"draw":i}
        for name,net in nets.items():
            out,h,_ = net(x,c,t,mask,research_features=True)
            u,z = paired(h,torch.cat([out[0][-1],c[...,None].float()],-1),
                         torch.ones_like(c,dtype=torch.bool),seed+4)
            loc = z[:,-1].long()
            z = z[:,:-1]
            a,b = derange(loc,seed+5)
            rand = torch.randperm(len(a),device=c.device,generator=torch.Generator(device=c.device).manual_seed(seed+6))
            true = supply(u[a],z[a])[1]
            null = supply(u[a],z[b])[1]
            global_null = supply(u[a],z[a[rand]])[1]
            row[name] = dict(**true,fixed_null=null["transfer"],global_null=global_null["transfer"],n=len(a))
        print(json.dumps(row,allow_nan=False),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
