"""Metadata only. Do not inspect any reserved signal or label arrays."""
from pathlib import Path
import json,hashlib,sys,time
OLD="""seed-3 angersurprise bcicompetitioniv1 confidence-figure-p1
confidence-figure-p2 confidence-text emobrain grasplifteeg inriabcichallenge
motormovementimagery raweegdata restingstate seed-4 seed-french seed-german
seed-neg seed-sleep-emo3 sienascalpeeg sleep-emo-mrx sleep-emo-tly
targetversusnon tuhartifact tuhepilepsy_19 tuhepilepsy_21 tuhepilepsy
tuhseizure_19_2 tuhseizure_19 tuhseizure tuhslowing""".split()

def inventory(old,new):
    sizes=[(k,(old/(k+'.hdf5')).stat().st_size) for k in OLD]
    m=(new/'manifest.json').read_bytes()
    digest=hashlib.sha256(m).hexdigest()
    assert digest=='3b91c124a2e876475e7c8c6d492ac1aa8938d223ddc81bbb177bec80759f013b'
    shards=json.loads(m)['shards']
    assert len(shards)==len(set(shards))==5656
    total=0
    for k in shards:
        size=(new/(k+'.f32')).stat().st_size
        assert size==json.loads((new/(k+'.json')).read_text())['bytes']
        total+=size
    print(json.dumps(dict(legacy_files=len(sizes),legacy_bytes=sum(v for _,v in sizes),
         size_sha=hashlib.sha256(json.dumps(sizes).encode()).hexdigest(),
         new_bytes=total,new_shards=len(shards),manifest=digest)))

if __name__=='__main__':
    inventory(*map(Path,sys.argv[1:]))
