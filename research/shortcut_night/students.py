"""Generate missing student exports from verified private full model exports."""
import sys
from night import *

def extract(key):
    w = Path('full')/f'{key}.pt'
    source = json.loads(w.with_suffix('.json').read_text())
    assert sha(w)==source['output']
    net = EEGJEPA()
    net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    p = Path('exports')/w.name
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        assert sha(p)==json.loads(p.with_suffix('.json').read_text())['output']
        assert all(torch.equal(v,net.context_encoder.state_dict()[k])
                   for k,v in torch.load(p,map_location='cpu',weights_only=True).items())
        return
    torch.save(net.context_encoder.state_dict(),p.with_suffix('.part'))
    p.with_suffix('.part').replace(p)
    atomic(p.with_suffix('.json'),dict(input=source['input'],output=sha(p)))

if __name__=='__main__':
    for key in sys.argv[1:]:
        extract(key)
