"""Periodically rebuild private aggregate tables without publishing intermediate fits."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path

def ready():
    from research.ns02.tasks import frozen_jobs,adaptation_jobs,tags
    q=json.loads(Path(__file__).with_name('actual.json').read_text())
    if not all(Path('runs',t,'complete.json').is_file() for lane in q['lanes'] for t in lane):
        return False
    return (len(set(tags()))==30 and next(frozen_jobs(),None) is None
            and next(adaptation_jobs(True),None) is None)

def main():
    os.umask(0o077)
    with Path('finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                final=ready()
                for name in ('audit','results'):
                    subprocess.run([sys.executable,'-m','research.ns02.'+name],check=True)
                print(time.ctime(),'final',final,flush=True)
                if final: return
            except Exception:
                traceback.print_exc()
            time.sleep(1800)

if __name__=='__main__':
    main()
