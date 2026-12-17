"""Produce a checked, private optimizer handoff with no subject identifiers."""
from night import *

def bridge(s,a):
    out = Path('bridge')
    out.mkdir(exist_ok=True)
    src = checkpoint(s,a,1000)
    d = torch.load(src,map_location='cpu',weights_only=False)
    cfg = d['cfg']
    assert d['step']==1000 and cfg['arm']==a and cfg['seed']==s
    net = EEGJEPA()
    net.load_state_dict(d['model'])
    tmp = out/f'{s}-{a}.part'
    torch.save({k:d[k] for k in ['cfg','optimizer','model','step']},tmp)
    (out/f'{s}-{a}.sha').write_text(sha(tmp))
    tmp.replace(out/f'{s}-{a}.pt')

if __name__=='__main__':
    for s in SPEC['seeds']:
        for a in SPEC['arms']+['RMS']:
            bridge(s,a)
