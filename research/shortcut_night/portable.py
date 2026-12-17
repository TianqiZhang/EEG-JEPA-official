"""Private compute fallback. Replace identity and record keys before staging in another controlled run."""
from night import *

def prepare():
    pool = Pool(POOL,100)
    source = json.loads(POOL.read_text())
    assert all(len(g)==1 for g in pool.groups)
    out = Path('portable')
    out.mkdir(exist_ok=True)
    spec = dict(split='train',format=source['format'],audit_sha256=source['audit_sha256'],
                array='train.npy',sha256=source['sha256'],original=pool.digest,
                rows=[[str(pool.people[i]+1),str(pool.people[i]+1),r[2]] for i,r in enumerate(source['rows'])])
    atomic(out/'manifest.json',spec)
    for s in SPEC['seeds']:
        path = origin(s)
        info = json.loads((path/'config.json').read_text())
        atomic(out/f'{s}.json',dict(init=info['init'],trace=[{k:r[k] for k in ('batch','loss')}
            for r in map(json.loads,(path/'trace.jsonl').read_text().splitlines())]))
    print(sha(out/'manifest.json'))

if __name__=='__main__':
    prepare()
