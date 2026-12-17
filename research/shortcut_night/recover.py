"""Export only evaluated states from a second host, if used. Ahost is deliberately separate."""
from night import *

def recover(s,a):
    out = Path('standby')/f'{s}-{a}'
    done = json.loads((out/'done.json').read_text())
    assert done['trace']==sha(out/'trace.jsonl') and done['step']==4000
    key = f'{s}-{"Ahost" if a=="A" else a}-4000'
    w = out/'step-4000.pt'
    d = torch.load(w,map_location='cpu',weights_only=False)
    assert d['cfg']==done['cfg']
    net = EEGJEPA()
    net.load_state_dict(d['model'])
    for name,module in [('full',net),('exports',net.context_encoder)]:
        path = Path(name)
        path.mkdir(exist_ok=True)
        tmp = path/f'{key}.part'
        torch.save(module.state_dict(),tmp)
        p = path/f'{key}.pt'
        tmp.replace(p)
        atomic(p.with_suffix('.json'),dict(input=sha(w),output=sha(p)))

if __name__=='__main__':
    for key in sys.argv[1:]:
        recover(*key.split('-'))
