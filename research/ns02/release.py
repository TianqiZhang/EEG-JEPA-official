"""Publish audited prefix digests for the dispatcher as packing progresses."""
import sys,json,time,subprocess,hashlib
from pathlib import Path

def main():
    root=Path('pool_v1')
    ready=Path('locked.json')
    state=json.loads(ready.read_text()) if ready.exists() else {}
    for hours in [100,500,2500]:
        while (root/'train.f32').stat().st_size<hours*120*456000:
            if (root/'complete').exists(): raise RuntimeError('supply exhausted; apply downgrade')
            time.sleep(30)
        subprocess.run([sys.executable,'-m','research.ns02.runner','seal',str(hours)],check=True)
        manifest=root/f'{hours}.json'
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        if hours==100: assert digest=='cb6485309060d0e562af0a9d3c26583daf2d7fe7324b30b48c63ff9d31dba468'
        assert state.setdefault(str(hours),digest)==digest
        temp=ready.with_suffix('.tmp')
        temp.write_text(json.dumps(state))
        temp.replace(ready)
        print('sealed',hours,digest,flush=True)

if __name__=='__main__':
    main()
