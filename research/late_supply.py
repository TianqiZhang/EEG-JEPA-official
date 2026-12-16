"""Post hoc A trajectory check on fixed training-pool draws without updates."""
import json
import sys
from pathlib import Path

import torch

from research.train import EEGJEPA, Pool, indices_to_binary_mask, mask_stream
from research.objectives import extra


@torch.no_grad()
def main(manifest, directory):
    torch.cuda.set_per_process_memory_fraction(.25)
    pool = Pool(manifest,100)
    models = {}
    for step in (100,500,1000,2000):
        state = torch.load(directory/f"step-{step}.pt",map_location="cpu",weights_only=False)
        if state["cfg"]["train"]!=pool.digest or state["cfg"]["arm"]!="A":
            raise ValueError("trajectory mismatch")
        net = EEGJEPA()
        net.load_state_dict(state["model"])
        models[step] = net.cuda().train()
    del state
    for index,c,t in mask_stream(7,128,2000,2020,6):
        seed = 7*10**7+10*index
        _,x = pool.sample(seed,128)
        x,c,t = x.cuda()/100,c.cuda(),t.cuda()
        mask = indices_to_binary_mask(t,*x.shape[:3])
        for step,net in models.items():
            torch.manual_seed(seed+2)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out,h,_ = net(x,c,t,mask,research_features=True)
            _,metrics = extra("D",h.float(),out[0][-1].float(),torch.ones_like(c,dtype=torch.bool),seed+4)
            print(json.dumps(dict(step=step,draw=index,**metrics),allow_nan=False),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
