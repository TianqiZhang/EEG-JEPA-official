"""Export students only for local DEV. Full historical states for CPU mechanism checks."""
from night import *

def export(key,full=False):
    start = time.time()
    s,a,i = key.split('-')
    seed,step = int(s),int(i)
    export_dir = Path('full' if full else 'exports')
    export_dir.mkdir(exist_ok=True)
    p = export_dir/f'{key}.pt'
    src = checkpoint(seed,a,step)
    digest = sha(src)
    if p.exists() and p.with_suffix('.json').exists():
        info = json.loads(p.with_suffix('.json').read_text())
        if info['input']==digest and info['output']==sha(p):
            return
    net = EEGJEPA()
    load(net,seed,a,step)
    tmp = p.with_suffix('.part')
    torch.save((net if full else net.context_encoder).state_dict(),tmp)
    tmp.replace(p)
    atomic(p.with_suffix('.json'),dict(input=digest,output=sha(p),seconds=time.time()-start))

if __name__=='__main__':
    for key in sys.argv[2:]:
        export(key,sys.argv[1]=='full')
