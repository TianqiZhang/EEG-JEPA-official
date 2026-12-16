"""CUDA FP32 parity and BF16 numerical smoke on deterministic synthetic inputs."""
import copy
import json

import torch

from research.train import EEGJEPA, schedule, update


def run():
    torch.manual_seed(7)
    model = EEGJEPA().cuda()
    ix = torch.randperm(570,device="cuda").repeat(2,1)
    x = .2 * torch.randn(2,19,30,200,device="cuda")

    def step(net, upstream=False, bf16=False):
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                      weight_decay=.05)
        return update(net,optimizer,x,ix[:,:300],ix[:,300:],schedule(1,20),"A",0.,42,
                      upstream=upstream,bf16=bf16,calibration=bf16)
    base = copy.deepcopy(model)
    ref = step(base,upstream=True)
    net = copy.deepcopy(model)
    actual = step(net)
    torch.testing.assert_close(ref,actual,atol=1e-6,rtol=1e-5)
    for p,q in zip(base.parameters(),net.parameters()):
        torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-5)
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
    print(json.dumps(dict(fp32=actual,bf16=step(model,bf16=True),
                          device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                          peak=torch.cuda.max_memory_allocated()),allow_nan=False))


if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.15)
    run()
