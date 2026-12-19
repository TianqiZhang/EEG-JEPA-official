"""Private candidate index. Read enrollment metadata only, never labels or EEG arrays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from research.ns02.capacity import HOLD, match
from research.ns02.pack import DB
from research.pilot import inside
from research.shortcut_night.summarize import save


def normalized(c):
    return re.sub(r'-(REF|LE|AVG)$', '', c.strip().upper().removeprefix('EEG '))


def screen(row, raw):
    digest = hashlib.sha256(raw).hexdigest()
    if row['admission_sha256'] and digest != row['admission_sha256']:
        raise ValueError('digest')
    report = json.loads(raw)
    binding = report['binding']
    p = binding['plan']
    if (p['dataset_id'] != row['dataset_id'] or p['relative_path'] != row['relative_path']
            or binding['size'] != row['output_bytes']):
        raise ValueError('binding')
    if p['source_signature']['kind'] != 'continuous':
        return ('noncontinuous', 0, 0, digest)
    total = trimmed = 0
    legacy = False
    for seg in report['segments']:
        if seg['status'] != 'ACCEPT' or 'pre_record_exclusion_status' in seg:
            continue
        if not match(Counter(map(normalized, seg['effective_channels'])), 1)['with_alias']:
            continue
        n = seg['output_stop'] - seg['output_start']
        if 'source_position' in seg:
            if seg['source_position']['achieved_output_sfreq'] != 200:
                raise ValueError('rate')
        else:
            legacy = True
            if p.get('target_sfreq') != 200 or abs((seg['stop_seconds']-seg['start_seconds'])*200-n) > 1:
                raise ValueError('unverified_clock')
        if n < 0:
            raise ValueError('clock')
        total += n // 6000
        trimmed += (n - (24000 if n >= 30000 else 0)) // 6000
    status = 'candidate_legacy' if legacy else 'candidate'
    return (status if total else 'no_window', total, trimmed, digest)


def inspect(row):
    try:
        root = Path(os.environ['DELIVERY']).resolve()
        return (*screen(row, inside(root, row['admission']).read_bytes()), row['delivery_id'])
    except Exception as exc:
        return ('error_' + type(exc).__name__, 0, 0, '', row['delivery_id'])


def summarize(c):
    for key, name in [('source','catalog_sources'), ('primary_class','catalog_classes')]:
        rows = c.execute(f"""select coalesce({key},'unknown') as category, count(*) records,
            sum(usable_duration_seconds)/3600 as registered_h,
            sum(output_bytes)/1e12 as tb, sum(selected_channels is null) missing_channels,
            sum(case when selected_channels>=19 then slots else 0 end)/120.0 as n19_h,
            sum(case when status!='excluded' and selected_channels>=19 then slots else 0 end)/120.0 as unheld19_h,
            sum(case when status!='excluded' and selected_channels is null then slots else 0 end)/120.0 as unknown_h,
            sum(status='pending') pending, sum(status like 'error_%') errors,
            sum(windows)/120.0 as segment_h, sum(trimmed)/120.0 as trimmed_h
            from inventory group by {key} order by registered_h desc""")
        save(Path('tables'), name, [dict(r) for r in rows])


def main():
    assert hashlib.sha256(Path('db').read_bytes()).hexdigest() == DB
    c = sqlite3.connect('candidate-v1.sqlite',uri=True)
    c.row_factory = sqlite3.Row
    c.execute("attach database ? as src", (Path('db').resolve().as_uri()+'?mode=ro',))
    if not c.execute("select 1 from sqlite_master where name='inventory'").fetchone():
        c.execute('begin')
        c.execute("""create table inventory as select delivery_id, source,dataset_id,subject,
            primary_class,selected_channels,usable_duration_seconds,output_bytes,
            cast(usable_duration_seconds/30 as integer) slots,
            case when replace(dataset_id,'ds','on') in (""" + ','.join('?' for _ in HOLD) + """)
            then 'excluded' when selected_channels<19 or usable_duration_seconds<30 then 'small'
            else 'pending' end status, 0 windows,0 trimmed,'' digest from src.recordings""", sorted(HOLD))
        c.execute('create unique index idx_delivery on inventory(delivery_id)')
        c.commit()
    c.execute("update inventory set status='pending' where status='error_KeyError'")
    c.commit()
    summarize(c)
    start = time.monotonic()
    pending = list(map(dict,c.execute("""select r.delivery_id,r.dataset_id,r.admission,r.admission_sha256,
        r.output_bytes,r.relative_path from src.recordings r join inventory i using(delivery_id)
        where i.status='pending' order by r.delivery_id""")))
    print('pending',len(pending),flush=True)
    with ThreadPoolExecutor(6) as pool:
        for j in range(0,len(pending),500):
            batch = list(pool.map(inspect,pending[j:j+500]))
            c.executemany('update inventory set status=?,windows=?,trimmed=?,digest=? where delivery_id=?',batch)
            c.commit()
            if j % 500 == 0:
                print(j+len(batch),round(time.monotonic()-start,1),Counter(b[0] for b in batch),flush=True)
    summarize(c)
    print('finished',round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    with Path('catalog.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
