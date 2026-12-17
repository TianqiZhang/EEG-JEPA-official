"""FP32 rFFT invariance on all real scoring windows, in bounded chunks."""
from pathlib import Path
import torch
import numpy as np
from standby import inputs
from diagnose import phase
from summarize import save

def run(out):
    torch.set_num_threads(3)
    panel,pool = inputs()
    data = torch.from_numpy(np.array(pool.data[panel['ids']])).flatten(2)/100
    rows = []
    for share in (True,False):
        gen = torch.Generator().manual_seed(20261217)
        errors = []
        for x in data.split(16):
            f = torch.fft.rfft(x)
            g = torch.fft.rfft(phase(x,share,gen))
            power = (f.abs()-g.abs()).norm(dim=-1)/f.norm(dim=-1)
            dc = (f[...,[0,-1]]-g[...,[0,-1]]).abs()
            cross = []
            for i in range(19):
                u = f*f[:,i:i+1].conj()
                v = g*g[:,i:i+1].conj()
                cross.append(((u-v).norm(dim=-1)/u.norm(dim=-1)).max())
            errors.append([power.max().item(),dc.max().item(),max(cross).item()])
        amp,dc,cross = np.max(errors,0)
        assert amp<1e-5 and (cross<1e-5 if share else cross>.1)
        rows.append(dict(phase='shared' if share else 'independent',windows=len(data),
                         max_relative_l2_magnitude=amp,max_absolute_dc_nyquist=dc,max_relative_l2_cross=cross))
    save(out,'invariance',rows)

if __name__=='__main__':
    run(Path('dev/public'))
